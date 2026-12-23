"""
Deletion test: remove the species an explanation ranks first and see how each model's prediction moves.

Deleting a species sets its abundance bin to 0 (absent). For the transformer this
turns its token into S+A0, the reference of the IG baseline; for the random
forest it sets the feature to 0, the reference of zero-background TreeSHAP. Both
are values that occur in real samples, since most species are absent from any
one sample.

Deletion orders (present species only; ties broken at random)
    ig_support          transformer IG supporting its own prediction, strongest first
    ig_oppose           transformer IG opposing its own prediction, strongest first
    ig_magnitude        |IG|, largest first, either sign
    attn_all_layers     [CLS] attention, mean over all layers and heads, largest first
    attn_last_layer     [CLS] attention, mean over the last layer's heads, largest first
    shap0_support       forest zero-background TreeSHAP supporting the forest's prediction
    shap0_oppose        ... opposing the forest's prediction
    shap0_magnitude     |zero-background SHAP|, largest first
    shap_path_support   forest path-dependent TreeSHAP supporting the forest's prediction
    abundance           most abundant first
    random<r>           random order, --random-repeats times
For each order and each k in --ks, the first min(k, length of the order) species
are deleted together and both models score the result. Each f in --fractions adds
a budget of ceil(f * n_present) species, so samples of different richness lose the
same share of their present species (row column frac; frac 0 marks a fixed-k row).

Inputs
    --ig-jsonl   per-sample file from attn_ig_per_sample.py (IG, attention, predictions)
    --rf-dir     output directory of rf_treeshap.py (run with --shap-split all, or
                 restrict this test to --split val)

Output
    <out>.parquet  one row per (sample, order, budget): k (species requested), frac,
                   n_deleted, transformer logit margin and p_IBD, forest p_IBD;
                   order "none", k 0 is the intact sample
    <out>.json     configuration and checks

Usage (from the repo root; the transformer part needs a GPU)
    python -m token_source_attributor.experiments.deletion_test \\
        --ig-jsonl results/attn_ig_per_sample.jsonl --rf-dir results/rf \\
        --out results/deletion_val --split val --fractions 0.1,0.25,0.5
    Forest only (CPU, no checkpoint needed): --models rf
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from token_source_attributor.data.dataset import BinnedMicrobiomeClassificationDataset
from token_source_attributor.experiments.attn_ig_per_sample import (
    DEFAULT_CHECKPOINT,
    DEFAULT_DATASET,
    load_model,
    reproduce_train_val_split,
)

DEFAULT_KS = (1, 2, 5, 10, 20)


def ranked(scores, candidates, rng, descending=True):
    """candidates sorted by score (largest first if descending), ties in random order."""
    candidates = np.asarray(candidates)
    if candidates.size == 0:
        return candidates
    key = np.asarray(scores, float)[candidates]
    tiebreak = rng.random(candidates.size)
    order = np.lexsort((tiebreak, -key if descending else key))
    return candidates[order]


def deletion_orders(record, shap_zero, shap_path, rf_pred_sign, bins, rng, random_repeats):
    """Species indices (0-based, token order) to delete, per order name."""
    t = record["tokens"]
    present = np.asarray(t["token_index"], int)
    n = bins.size
    ig = np.zeros(n); ig[present] = t["ig"]
    s = record["pred_sign"] * ig
    attn_all = np.zeros(n); attn_all[present] = t["attn_all_layers_mean"]
    attn_last = np.zeros(n); attn_last[present] = np.asarray(t["attn_last_layer_heads"], float).mean(0)
    r0 = rf_pred_sign * shap_zero
    rp = rf_pred_sign * shap_path

    orders = {
        "ig_support": ranked(s, present[s[present] > 0], rng),
        "ig_oppose": ranked(s, present[s[present] < 0], rng, descending=False),
        "ig_magnitude": ranked(np.abs(s), present, rng),
        "attn_all_layers": ranked(attn_all, present, rng),
        "attn_last_layer": ranked(attn_last, present, rng),
        "shap0_support": ranked(r0, present[r0[present] > 0], rng),
        "shap0_oppose": ranked(r0, present[r0[present] < 0], rng, descending=False),
        "shap0_magnitude": ranked(np.abs(r0), present, rng),
        "shap_path_support": ranked(rp, present[rp[present] > 0], rng),
        "abundance": ranked(bins.astype(float), present, rng),
    }
    for r in range(random_repeats):
        orders[f"random{r}"] = rng.permutation(present)
    return orders


@torch.no_grad()
def transformer_logits(model, bins, device, batch_size):
    """Logits [N, 2] for abundance-bin rows [N, S], through the same token path as the IG run."""
    backbone = model.backbone
    out = []
    for start in range(0, len(bins), batch_size):
        b = torch.as_tensor(bins[start:start + batch_size], dtype=torch.long, device=device)
        species = torch.arange(b.shape[1], device=device).expand(b.shape[0], -1)
        species_c, bins_c, mask_c = backbone.prepend_cls(species, b, torch.ones_like(b))
        species_emb, abundance_emb = backbone.build_source_embeddings(species_c, bins_c)
        tokens = backbone.compose_token_embedding(species_emb, abundance_emb)
        cls_state = backbone.forward_from_tokens(tokens, attention_mask=mask_c)["cls_state"]
        out.append(model.classifier(cls_state).cpu().double().numpy())  # MPS has no float64
    return np.concatenate(out)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ig-jsonl", required=True, type=Path)
    parser.add_argument("--rf-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="output path without extension")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--models", default="transformer,rf", help="transformer, rf, or both")
    parser.add_argument("--split", choices=("val", "train", "all"), default="val")
    parser.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)))
    parser.add_argument("--fractions", default="",
                        help="comma list of shares of present species to delete, e.g. 0.1,0.25,0.5")
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--min-present", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64, help="transformer forward batch")
    parser.add_argument("--chunk", type=int, default=64, help="samples per chunk of perturbations")
    parser.add_argument("--limit", type=int, default=None, help="only the first N eligible samples (smoke test)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    models = {m.strip() for m in args.models.split(",") if m.strip()}
    ks = [int(k) for k in args.ks.split(",") if k.strip()]
    fractions = [float(f) for f in args.fractions.split(",") if f.strip()]
    if any(not 0 < f <= 1 for f in fractions):
        raise SystemExit("--fractions must lie in (0, 1]")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(args.seed)

    dataset = BinnedMicrobiomeClassificationDataset(path=args.dataset)
    X = dataset.df[dataset.species_cols].to_numpy(dtype=np.int16)
    split = np.array(reproduce_train_val_split(len(dataset)))

    npz = np.load(args.rf_dir / "rf_treeshap.npz", allow_pickle=False)
    rf_row = {int(sn): i for i, sn in enumerate(npz["sample_number"])}
    rf = joblib.load(args.rf_dir / "rf_model.joblib") if "rf" in models else None
    model = load_model(args.checkpoint, dataset.num_species, device) if "transformer" in models else None

    records = []
    with open(args.ig_jsonl) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("record_type") != "sample" or d["n_present"] < args.min_present:
                continue
            if args.split != "all" and d["split"] != args.split:
                continue
            if d["sample_number"] not in rf_row:
                continue
            records.append(d)
    if args.limit is not None:
        records = records[: args.limit]
    print(f"{len(records)} samples | orders x budgets = {10 + args.random_repeats} x (k {ks}, frac {fractions})"
          f" | models {sorted(models)} | {device}")

    rows, checks = [], {"max_abs_margin_diff_vs_jsonl": 0.0, "max_abs_prob_diff_vs_rf_npz": 0.0}
    started = time.time()
    for c in range(0, len(records), args.chunk):
        chunk = records[c:c + args.chunk]
        perturbed, meta = [], []
        for d in chunk:
            sn = d["sample_number"]
            bins = X[sn]
            j = rf_row[sn]
            rf_pred_sign = 1 if npz["rf_prob_ibd"][j] >= 0.5 else -1
            orders = deletion_orders(d, npz["shap_zero_background"][j].astype(float),
                                     npz["shap_path_dependent"][j].astype(float), rf_pred_sign, bins, rng,
                                     args.random_repeats)
            base = dict(sample_number=sn, split=d["split"], label=d["label"], prediction_type=d["prediction_type"],
                        t_pred_sign=d["pred_sign"], rf_pred_sign=rf_pred_sign, n_present=d["n_present"])
            budgets = [(k, 0.0) for k in ks] + [(max(1, math.ceil(f * d["n_present"])), f) for f in fractions]
            perturbed.append(bins); meta.append({**base, "order": "none", "k": 0, "frac": 0.0, "n_deleted": 0})
            for name, order in orders.items():
                for k, frac in budgets:
                    drop = order[:k]
                    x = bins.copy(); x[drop] = 0
                    perturbed.append(x)
                    meta.append({**base, "order": name, "k": k, "frac": frac, "n_deleted": int(drop.size)})
        P = np.stack(perturbed)
        if model is not None:
            logits = transformer_logits(model, P, device, args.batch_size)
            margin = logits[:, 1] - logits[:, 0]
            prob = 1 / (1 + np.exp(-margin))
        if rf is not None:
            rf_prob = rf.predict_proba(P.astype(np.float32))[:, 1]
        for i, m in enumerate(meta):
            if model is not None:
                m["t_margin"] = float(margin[i]); m["t_prob_ibd"] = float(prob[i])
            if rf is not None:
                m["rf_prob_ibd"] = float(rf_prob[i])
        # consistency of the intact samples with the earlier runs
        intact = [i for i, m in enumerate(meta) if m["order"] == "none"]
        for i, d in zip(intact, chunk):
            if model is not None:
                checks["max_abs_margin_diff_vs_jsonl"] = max(checks["max_abs_margin_diff_vs_jsonl"],
                                                             abs(margin[i] - d["logit_margin"]))
            if rf is not None:
                checks["max_abs_prob_diff_vs_rf_npz"] = max(checks["max_abs_prob_diff_vs_rf_npz"],
                                                            abs(rf_prob[i] - npz["rf_prob_ibd"][rf_row[d["sample_number"]]]))
        rows.extend(meta)
        done = c + len(chunk)
        eta = (time.time() - started) / done * (len(records) - done)
        print(f"  {done}/{len(records)} samples | {len(rows)} rows | ETA {eta / 60:.1f} min", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.out.with_suffix(".parquet"), index=False)
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "n_samples": len(records), "ks": ks,
            "fractions": fractions,
            "checks": checks,
            "deletion": "abundance bin set to 0 (absent); transformer token -> S+A0, forest feature -> 0"}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    print(f"wrote {args.out.with_suffix('.parquet')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
