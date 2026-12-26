"""
Per-sample [CLS] attention vs integrated gradients (IG). Writes one JSON line per sample.

Primary attribution (every sample)
    IG of logit_IBD - logit_healthy with respect to the pre-LayerNorm source
    embeddings (species_embedding, abundance_mlp), with baseline S+MLP(0): the
    species embedding is unchanged and every abundance is bin 0, i.e. every
    species absent. Same settings as attribution/IG.py. Absent species get
    IG = 0 exactly, because their input equals the baseline.

Attention (every sample, present species only)
    tokens.attn_last_layer_heads   last layer, each head      [H][n_present]
    tokens.attn_all_layers_mean    all layers and heads mean  [n_present]
    The last-layer head average is the mean of the head rows. Values are the
    raw softmax weights, not renormalised over present species: for every head,
    sum(present) + absent_mass + cls_self = 1.

Baseline comparison (optional, a deterministic subset of samples)
    Completeness scalars only (baseline margin, sum of attributions, delta,
    relative delta), with IG in the post-LayerNorm per-source space: the two
    vectors species_ln(.) and abundance_ln(.) that are summed into each token.
    Zeroing the pre-LN embeddings instead would be a pure rescaling path
    through LayerNorm.
        zero_fused        species term 0, abundance term 0 (token = 0)
        species_only      species term kept, abundance term 0
        s_mlp0            abundance term LN(MLP(0)) (the primary baseline, in this space)
        s_mlp_mu_train    abundance term LN(MLP(mu_j)), mu_j = mean bin of species j
                          over the train split, zeros included, not rounded
        s_mlp_mu_healthy  as above, healthy (label 0) train samples only
    The <cls> position is identical to the input in every baseline.
    With --comparison-token-ig the per-token IG of every comparison baseline is
    kept too: tokens.ig_comparison[name] (present species, same order as
    tokens.ig) and baseline_comparison[name].absent_ig_sum (IG summed over the
    absent species, which is nonzero for the mu baselines).

Splits
    The classifier was trained on a 90/10 random_split (seed 42) of the same
    TSV. The split is reproduced here and stored per sample as "split".

Usage (from the repo root)
    python -m token_source_attributor.experiments.attn_ig_per_sample \\
        --out results/attn_ig_per_sample.jsonl --baseline-fraction 0.1

    Smoke test on CPU, 8 samples spread over the dataset, with consistency checks:
    python -m token_source_attributor.experiments.attn_ig_per_sample \\
        --out /tmp/attn_ig_smoke.jsonl --overwrite --limit 8 --sample-step 937 \\
        --batch-size 4 --internal-batch-size 8 --baseline-fraction 0.5 --check

    Pre-LN vs post-LN agreement run: the primary IG (pre-LN, S+MLP(0)) and the
    post-LN S+MLP(0) IG, token by token, for the comparison subset only (the
    same ~10% random samples as the baseline table, plus every misclassified
    sample). Every sample still gets a forward pass, to find the misclassified.
    python -m token_source_attributor.experiments.attn_ig_per_sample \\
        --out results/preln_postln_agreement.jsonl --baselines s_mlp0 \\
        --baseline-fraction 0.1 --subset-only --comparison-token-ig

    Rerun with --resume after an interruption: finished samples are skipped and
    an unfinished last line is dropped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from captum.attr import IntegratedGradients
from torch.utils.data import DataLoader, Dataset, random_split

from token_source_attributor.data.dataset import BinnedMicrobiomeClassificationDataset
from token_source_attributor.models.biomgpt import (
    BioMGPTEncoderBackbone,
    BioMGPTForSequenceClassification,
)

SCHEMA_VERSION = "attn_ig_per_sample.v1"
DEFAULT_DATASET = "src/token_source_attributor/data/classifier_stool_binned.tsv"
DEFAULT_CHECKPOINT = (
    "checkpoints_classifier/biomgpt_classify_1st_run_val-loss-0.21_val-acc-0.93acc.pt"
)
COMPARISON_BASELINES = (
    "zero_fused",
    "species_only",
    "s_mlp0",
    "s_mlp_mu_train",
    "s_mlp_mu_healthy",
)
PREDICTION_TYPES = {  # (label, pred)
    (1, 1): "true_positive",
    (0, 0): "true_negative",
    (0, 1): "false_positive",
    (1, 0): "false_negative",
}
# fields that must match when resuming into an existing file
RESUME_KEYS = (
    "schema_version",
    "dataset_path",
    "checkpoint_path",
    "selection",
    "ig",
    "baseline_comparison_config",
)


# ---------------------------------------------------------------- formatting

def rs(x, sig=6):
    """Scalar -> float rounded to `sig` significant digits (None if not finite)."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.{sig}g}")


def rl(values, sig=6):
    """1-D array-like -> list of rounded floats."""
    return [rs(v, sig) for v in np.asarray(values, dtype=np.float64).ravel().tolist()]


# ---------------------------------------------------------------- data/model

class IndexedDataset(Dataset):
    """Wraps the classification dataset so each item carries its row index."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        item = self.base[index]
        item["sample_number"] = index
        return item


def reproduce_train_val_split(n, train_frac=0.9, seed=42):
    """Same call as training/classifier_biomgpt.py, so the indices match training."""
    train_size = int(train_frac * n)
    train, _ = random_split(
        range(n),
        [train_size, n - train_size],
        generator=torch.Generator().manual_seed(seed),
    )
    split = ["val"] * n
    for index in train.indices:
        split[index] = "train"
    return split


def species_bin_means(dataset, split, label=None):
    """Mean abundance bin per species over the train split (zeros included)."""
    rows = np.array([s == "train" for s in split])
    if label is not None:
        rows &= dataset.df["Label"].to_numpy() == label
    values = dataset.df.loc[rows, dataset.species_cols].to_numpy(dtype=np.float64)
    return values.mean(axis=0), int(rows.sum())


def load_model(checkpoint_path, num_species, device):
    # hyperparameters as in training/classifier_biomgpt.py
    backbone = BioMGPTEncoderBackbone(
        num_species=num_species,
        max_bin=50,
        d_model=512,
        n_layers=8,
        n_heads=8,
        dim_feedforward=512,
        dropout=0.1,
    )
    model = BioMGPTForSequenceClassification(backbone=backbone, num_classes=2)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.to(device).eval()
    # IG needs gradients for the inputs only
    model.requires_grad_(False)
    return model


# ---------------------------------------------------------------- forwards

def margin_from_tokens(model, tokens, attention_mask):
    out = model.backbone.forward_from_tokens(tokens, attention_mask=attention_mask)
    logits = model.classifier(out["cls_state"])
    return logits[:, 1] - logits[:, 0]


def make_forward_fns(model):
    backbone = model.backbone

    def preln(species_emb, abundance_emb, attention_mask):
        tokens = backbone.compose_token_embedding(species_emb, abundance_emb)
        return margin_from_tokens(model, tokens, attention_mask)

    def postln(species_term, abundance_term, attention_mask):
        return margin_from_tokens(model, species_term + abundance_term, attention_mask)

    return preln, postln


@torch.no_grad()
def forward_with_cls_attention(model, species_emb, abundance_emb, attention_mask):
    """Logits [B, C] and the <cls> attention row of every layer and head [B, L, H, T]."""
    tokens = model.backbone.compose_token_embedding(species_emb, abundance_emb)
    out = model.backbone.forward_from_tokens(
        tokens,
        attention_mask=attention_mask,
        output_attentions=True,
        cls_attention_rows_only=True,
    )
    logits = model.classifier(out["cls_state"])
    cls_rows = torch.stack([attn[:, :, 0, :] for attn in out["attentions"]], dim=1)
    return logits, cls_rows


def run_ig(forward_fn, inputs, baselines, attention_mask, args):
    ig = IntegratedGradients(forward_fn)
    attributions, delta = ig.attribute(
        inputs=inputs,
        baselines=baselines,
        additional_forward_args=(attention_mask,),
        n_steps=args.n_steps,
        method="gausslegendre",
        internal_batch_size=args.internal_batch_size,
        return_convergence_delta=True,
    )
    with torch.no_grad():
        f_input = forward_fn(*inputs, attention_mask)
        f_baseline = forward_fn(*baselines, attention_mask)
    # sums in float64 on the CPU (MPS has no float64)
    sum_attr = sum(a.detach().cpu().double().flatten(1).sum(dim=1) for a in attributions)
    stats = {
        "f_input": f_input.detach().cpu().double().numpy(),
        "f_baseline": f_baseline.detach().cpu().double().numpy(),
        "sum_attr": sum_attr.numpy(),
        "delta": delta.detach().cpu().double().numpy(),
    }
    return attributions, stats


def completeness(stats, k):
    gap = stats["f_input"][k] - stats["f_baseline"][k]
    delta = stats["delta"][k]
    return {
        "baseline_margin": rs(stats["f_baseline"][k]),
        "sum_attr": rs(stats["sum_attr"][k]),
        "delta": rs(delta),
        "rel_delta": rs(abs(delta) / abs(gap)) if gap != 0 else None,
    }


@torch.no_grad()
def abundance_terms(backbone, bins, device):
    """abundance_ln(abundance_mlp(bin)) for float bins [S] -> [S, D]."""
    bins = torch.as_tensor(np.asarray(bins), dtype=torch.float32, device=device)
    return backbone.abundance_ln(backbone.abundance_mlp(bins.unsqueeze(-1)))


@torch.no_grad()
def comparison_baseline(name, species_term, abundance_term, reference_terms):
    """Baseline (species term, abundance term) for one comparison row; <cls> kept."""
    species_base = species_term.clone()
    abundance_base = abundance_term.clone()
    if name == "zero_fused":
        species_base[:, 1:] = 0
        abundance_base[:, 1:] = 0
    elif name == "species_only":
        abundance_base[:, 1:] = 0
    elif name == "s_mlp0":
        abundance_base[:, 1:] = reference_terms["zero"]
    elif name == "s_mlp_mu_train":
        abundance_base[:, 1:] = reference_terms["mu_train"]
    elif name == "s_mlp_mu_healthy":
        abundance_base[:, 1:] = reference_terms["mu_healthy"]
    else:
        raise ValueError(f"unknown baseline {name!r}")
    return species_base, abundance_base


def baseline_subset_reason(sample_number, misclassified, args):
    """'random' (unbiased subsample), 'misclassified', or None. Stable across runs."""
    if args.baseline_fraction > 0:
        digest = hashlib.md5(f"{args.baseline_salt}:{sample_number}".encode()).hexdigest()
        if int(digest[:8], 16) / 2**32 < args.baseline_fraction:
            return "random"
    if misclassified and args.baseline_misclassified:
        return "misclassified"
    return None


# ---------------------------------------------------------------- records

def build_record(i, batch, split, probs, logits, cls_rows, token_ig, primary, comparison, reasons,
                 comparison_tokens=None):
    sample_number = int(batch["sample_number"][i])
    label = int(batch["label"][i])
    pred = int(probs[i].argmax())
    bins = batch["abundance_bins"][i].numpy()
    species_ids = batch["species_ids"][i].numpy()

    present = np.flatnonzero(bins > 0)
    absent = np.flatnonzero(bins == 0)
    # sequence positions are shifted by one because <cls> sits at position 0
    last = cls_rows[i, -1].astype(np.float64)                     # [H, T]
    all_mean = cls_rows[i].astype(np.float64).mean(axis=(0, 1))   # [T]

    p = probs[i].astype(np.float64)
    record = {
        "record_type": "sample",
        "sample_number": sample_number,
        "sample_id": batch["sample_id"][i],
        "study_id": batch["study_id"][i],
        "disease": batch["disease"][i],
        "split": split[sample_number],
        "label": label,
        "pred": pred,
        "prediction_type": PREDICTION_TYPES[(label, pred)],
        "prob_healthy": rs(p[0]),
        "prob_ibd": rs(p[1]),
        "confidence": rs(p.max()),
        "entropy": rs(-(p * np.log(p + 1e-12)).sum()),
        "logit_margin": rs(logits[i, 1] - logits[i, 0]),
        "pred_sign": 1 if pred == 1 else -1,
        "label_sign": 1 if label == 1 else -1,
        "n_present": int(present.size),
        "ig": completeness(primary, i),
        "attn": {
            "last_layer_heads": {
                "cls_self": rl(last[:, 0]),
                "absent_mass": rl(last[:, absent + 1].sum(axis=1)),
            },
            "all_layers_mean": {
                "cls_self": rs(all_mean[0]),
                "absent_mass": rs(all_mean[absent + 1].sum()),
            },
        },
        "tokens": {
            "token_index": present.tolist(),
            "species_id": species_ids[present].tolist(),
            "abundance_bin": bins[present].tolist(),
            "ig": rl(token_ig[i, present]),
            "attn_last_layer_heads": [rl(row[present + 1]) for row in last],
            "attn_all_layers_mean": rl(all_mean[present + 1]),
        },
    }
    if reasons[i] is not None:
        record["baseline_subset"] = reasons[i]
        record["baseline_comparison"] = comparison[i]
        if comparison_tokens:
            record["tokens"]["ig_comparison"] = {}
            for name, values in comparison_tokens[i].items():
                record["tokens"]["ig_comparison"][name] = rl(values[present])
                record["baseline_comparison"][name]["absent_ig_sum"] = rs(values[absent].sum())
    return record


def subset_batch(batch, keep):
    """The rows `keep` (a list of positions) of a collated batch: tensors and lists."""
    return {
        key: value[keep] if torch.is_tensor(value) else [value[i] for i in keep]
        for key, value in batch.items()
    }


# ---------------------------------------------------------------- checks

def run_checks(model, batch_tensors, logits, cls_rows, token_ig, primary, device,
               comparison=None, comparison_tokens=None):
    """Consistency checks for --check (smoke tests). Returns a list of failures."""
    species_ids, bins, mask, labels = batch_tensors
    failures = []
    with torch.no_grad():
        ref = model(
            species_ids=species_ids,
            abundance_bins=bins,
            attention_mask=mask,
            labels=labels.to(device),
            output_attentions=True,
        )
    ref_logits = ref["logits"].cpu().numpy()
    ref_attn = ref["cls_attention"].cpu().numpy()  # all layers and heads, <cls> dropped

    margin = logits[:, 1] - logits[:, 0]
    checks = {
        "logits vs model.forward": np.abs(logits - ref_logits).max(),
        "all-layer attention vs model.cls_attention": np.abs(
            cls_rows.mean(axis=(1, 2))[:, 1:] - ref_attn
        ).max(),
        "attention rows sum to 1": np.abs(cls_rows.sum(axis=-1) - 1).max(),
        "IG on absent species": np.abs(token_ig[bins.cpu().numpy() == 0]).max(),
        "IG forward vs logit margin": np.abs(primary["f_input"] - margin).max(),
    }
    tolerances = {
        "logits vs model.forward": 1e-4,
        "all-layer attention vs model.cls_attention": 1e-6,
        "attention rows sum to 1": 1e-4,
        "IG on absent species": 0.0,
        "IG forward vs logit margin": 1e-3,
    }
    absent = bins.cpu().numpy() == 0
    for i, per_baseline in (comparison_tokens or {}).items():
        for name, values in per_baseline.items():
            key = f"token IG sum vs sum_attr ({name})"
            diff = abs(values.sum() - comparison[i][name]["sum_attr"])
            checks[key] = max(checks.get(key, 0.0), diff)
            tolerances[key] = 1e-3
            if name == "s_mlp0":
                key = "post-LN s_mlp0 IG on absent species"
                checks[key] = max(checks.get(key, 0.0), np.abs(values[absent[i]]).max(initial=0.0))
                tolerances[key] = 1e-5
    for name, value in checks.items():
        ok = value <= tolerances[name]
        print(f"    check {'ok  ' if ok else 'FAIL'} {name}: max abs diff {value:.3g}")
        if not ok:
            failures.append(name)
    return failures


# ---------------------------------------------------------------- io

def read_existing(path):
    """(metadata, finished sample numbers, byte length of complete valid lines)."""
    data = path.read_bytes()
    metadata, done, valid_len = None, set(), 0
    for raw in data.split(b"\n")[:-1]:  # the last piece is empty or an unfinished line
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            break
        valid_len += len(raw) + 1
        if record.get("record_type") == "run_metadata":
            metadata = record
        elif record.get("record_type") == "sample":
            done.add(record["sample_number"])
    return metadata, done, valid_len


def git_info():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def selection_config(args):
    selection = {"limit": args.limit, "sample_step": args.sample_step}
    if args.subset_only:  # only when set, so files from earlier runs still resume
        selection["subset_only"] = "baseline comparison subset (random fraction + misclassified)"
    return selection


def build_metadata(args, dataset, model, split, selected, baselines, mu, device):
    commit, dirty = git_info()
    backbone = model.backbone
    metadata = {
        "record_type": "run_metadata",
        "schema_version": SCHEMA_VERSION,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "command": " ".join(sys.argv),
        "dataset_path": args.dataset,
        "checkpoint_path": args.checkpoint,
        "num_samples_dataset": len(dataset),
        "num_samples_selected": len(selected),
        "selection": selection_config(args),
        "num_species": dataset.num_species,
        "n_layers": len(backbone.layers),
        "n_heads": backbone.layers[0].self_attn.num_heads,
        "d_model": backbone.d_model,
        "split": {
            "method": "torch random_split 90/10, generator seed 42 (training/classifier_biomgpt.py)",
            "n_train": split.count("train"),
            "n_val": split.count("val"),
        },
        "device": str(device),
        "torch_version": torch.__version__,
        "label_map": {"0": "healthy", "1": "IBD"},
        "token_filter": "abundance_bin > 0 (present species); attention on absent species is summed into absent_mass",
        "ig": {
            "target": "logit_ibd - logit_healthy",
            "method": "gausslegendre",
            "n_steps": args.n_steps,
            "input_space": "pre-LayerNorm source embeddings (species_embedding, abundance_mlp)",
            "baseline": "S+MLP(0): species embedding unchanged, abundance_mlp(bin 0) at every position",
            "token_ig": "sum over the species and abundance channels and the d_model dims",
        },
        "attention": {
            "last_layer_heads": "<cls> query row of the last layer, per head",
            "all_layers_mean": "<cls> query row averaged over all layers and heads",
            "normalisation": "raw softmax weights; per head, sum(present) + absent_mass + cls_self = 1",
        },
        "baseline_comparison_config": None,
    }
    if baselines:
        metadata["baseline_comparison_config"] = {
            "baselines": list(baselines),
            "input_space": "post-LayerNorm per-source terms: species_ln(species_embedding), abundance_ln(abundance_mlp(bin)); token = their sum",
            "definitions": {
                "zero_fused": "species term 0, abundance term 0",
                "species_only": "species term kept, abundance term 0",
                "s_mlp0": "abundance term abundance_ln(abundance_mlp(0))",
                "s_mlp_mu_train": "abundance term abundance_ln(abundance_mlp(mu_train_j)); mu over train split, zeros included, not rounded",
                "s_mlp_mu_healthy": "as s_mlp_mu_train, healthy (label 0) train samples only",
                "cls": "the <cls> position is identical to the input in every baseline",
            },
            "token_ig": (
                "tokens.ig_comparison[name]: per-token IG (present species, order of tokens.ig); "
                "baseline_comparison[name].absent_ig_sum: IG summed over absent species"
                if args.comparison_token_ig else None
            ),
            "subset": {
                "fraction": args.baseline_fraction,
                "include_all_misclassified": args.baseline_misclassified,
                "salt": args.baseline_salt,
                "note": "baseline_subset = 'random' marks the unbiased subsample; 'misclassified' marks extra error samples",
            },
        }
    if mu:
        metadata["mu"] = {
            "mu_train_n_samples": mu["n_train"],
            "mu_healthy_n_samples": mu["n_healthy"],
            "mu_train": rl(mu["mu_train"]),
            "mu_healthy": rl(mu["mu_healthy"]),
        }
    return metadata


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="output .jsonl path")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu or mps")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=150, help="IG integration steps")
    parser.add_argument("--internal-batch-size", type=int, default=128,
                        help="IG micro-batch (sample x step rows per forward)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N selected samples")
    parser.add_argument("--sample-step", type=int, default=1, help="take every k-th dataset row")
    parser.add_argument("--baselines", default="all",
                        help="comparison baselines: 'all', 'none' or a comma list of " + ", ".join(COMPARISON_BASELINES))
    parser.add_argument("--baseline-fraction", type=float, default=0.1,
                        help="random share of samples that also get the baseline comparison")
    parser.add_argument("--no-baseline-misclassified", dest="baseline_misclassified", action="store_false",
                        help="do not add every misclassified sample to the comparison subset")
    parser.add_argument("--baseline-salt", default="attn-ig-v1", help="salt for the subset hash")
    parser.add_argument("--subset-only", action="store_true",
                        help="IG and records only for the comparison subset; the rest get a forward pass only")
    parser.add_argument("--comparison-token-ig", action="store_true",
                        help="also store the per-token IG of every comparison baseline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="continue an existing output file")
    group.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    parser.add_argument("--check", action="store_true",
                        help="consistency checks against model.forward (needs full attention matrices: small batches only)")
    return parser.parse_args(argv)


def resolve_baselines(spec):
    if spec == "none":
        return ()
    if spec == "all":
        return COMPARISON_BASELINES
    names = tuple(name.strip() for name in spec.split(",") if name.strip())
    unknown = [name for name in names if name not in COMPARISON_BASELINES]
    if unknown:
        raise SystemExit(f"unknown baselines: {unknown}")
    return names


def main(argv=None):
    args = parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    # full fp32 matmuls: IG completeness is sensitive to TF32 rounding
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    baselines = resolve_baselines(args.baselines)
    if args.baseline_fraction <= 0 and not args.baseline_misclassified:
        baselines = ()
    if args.subset_only and not baselines:
        raise SystemExit("--subset-only needs comparison baselines and a nonempty subset")

    dataset = BinnedMicrobiomeClassificationDataset(path=args.dataset)
    split = reproduce_train_val_split(len(dataset))
    model = load_model(args.checkpoint, dataset.num_species, device)
    backbone = model.backbone
    fwd_preln, fwd_postln = make_forward_fns(model)

    selected = list(range(0, len(dataset), args.sample_step))
    if args.limit is not None:
        selected = selected[: args.limit]

    mu = None
    reference_terms = {}
    if baselines:
        mu_train, n_train = species_bin_means(dataset, split)
        mu_healthy, n_healthy = species_bin_means(dataset, split, label=0)
        mu = {"mu_train": mu_train, "mu_healthy": mu_healthy, "n_train": n_train, "n_healthy": n_healthy}
        reference_terms = {
            "zero": abundance_terms(backbone, np.zeros(dataset.num_species), device),
            "mu_train": abundance_terms(backbone, mu_train, device),
            "mu_healthy": abundance_terms(backbone, mu_healthy, device),
        }

    metadata = build_metadata(args, dataset, model, split, selected, baselines, mu, device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists() and args.out.stat().st_size > 0:
        if args.overwrite:
            args.out.write_text("", encoding="utf-8")
        elif args.resume:
            existing, done, valid_len = read_existing(args.out)
            if existing is None:
                raise SystemExit(f"{args.out} has no run_metadata line; use --overwrite")
            mismatched = [k for k in RESUME_KEYS if existing.get(k) != metadata.get(k)]
            if mismatched:
                raise SystemExit(f"cannot resume: settings differ from the existing file in {mismatched}")
            if valid_len < args.out.stat().st_size:
                with args.out.open("r+b") as fh:
                    fh.truncate(valid_len)
                print(f"dropped an unfinished last line from {args.out}")
        else:
            raise SystemExit(f"{args.out} exists; pass --resume or --overwrite")
    if not done and (not args.out.exists() or args.out.stat().st_size == 0):
        with args.out.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(metadata) + "\n")

    to_run = [index for index in selected if index not in done]
    print(
        f"device {device} | {len(selected)} selected, {len(done)} already done, {len(to_run)} to run | "
        f"comparison baselines: {', '.join(baselines) if baselines else 'none'}"
    )
    if not to_run:
        return 0

    loader = DataLoader(IndexedDataset(dataset, to_run), batch_size=args.batch_size, shuffle=False)
    failures = []
    started = time.time()
    finished = 0  # samples processed (forward pass at least)
    written = 0   # records written

    for batch_index, batch in enumerate(loader):
        batch_start = time.time()
        species_ids = batch["species_ids"].to(device)
        bins = batch["abundance_bins"].to(device)
        mask = batch["attention_mask"].to(device)

        species_ids_c, bins_c, mask_c = backbone.prepend_cls(species_ids, bins, mask)
        with torch.no_grad():
            species_emb, abundance_emb = backbone.build_source_embeddings(species_ids_c, bins_c)
            _, abundance_base = backbone.build_source_embeddings(species_ids_c, torch.zeros_like(bins_c))

        logits_t, cls_rows_t = forward_with_cls_attention(model, species_emb, abundance_emb, mask_c)
        logits_cpu = logits_t.cpu().double()
        logits = logits_cpu.numpy()
        probs = torch.softmax(logits_cpu, dim=1).numpy()
        cls_rows = cls_rows_t.cpu().numpy()

        labels = batch["label"].tolist()
        preds = probs.argmax(axis=1).tolist()
        reasons = [
            baseline_subset_reason(int(n), labels[i] != preds[i], args) if baselines else None
            for i, n in enumerate(batch["sample_number"].tolist())
        ]
        finished += len(reasons)
        if args.subset_only:
            keep = [i for i, reason in enumerate(reasons) if reason is not None]
            if not keep:
                continue
            keep_t = torch.tensor(keep, device=device)
            species_ids, bins, mask, mask_c = species_ids[keep_t], bins[keep_t], mask[keep_t], mask_c[keep_t]
            species_emb, abundance_emb = species_emb[keep_t], abundance_emb[keep_t]
            abundance_base = abundance_base[keep_t]
            logits, probs, cls_rows = logits[keep], probs[keep], cls_rows[keep]
            reasons = [reasons[i] for i in keep]
            batch = subset_batch(batch, keep)

        # primary IG, S+MLP(0) in the pre-LN space
        (attr_species, attr_abundance), primary = run_ig(
            fwd_preln, (species_emb, abundance_emb), (species_emb, abundance_base), mask_c, args
        )
        token_ig = (attr_species + attr_abundance).cpu().double().sum(dim=-1)[:, 1:].numpy()
        del attr_species, attr_abundance

        # baseline comparison on the subset
        comparison, comparison_tokens = {}, {}
        chosen = [i for i, reason in enumerate(reasons) if reason is not None]
        if chosen:
            chosen_t = torch.tensor(chosen, device=device)
            with torch.no_grad():
                species_term = backbone.species_ln(species_emb[chosen_t])
                abundance_term = backbone.abundance_ln(abundance_emb[chosen_t])
            for name in baselines:
                base = comparison_baseline(name, species_term, abundance_term, reference_terms)
                attrs, stats = run_ig(fwd_postln, (species_term, abundance_term), base, mask_c[chosen_t], args)
                if args.comparison_token_ig:
                    tok = (attrs[0] + attrs[1]).cpu().double().sum(dim=-1)[:, 1:].numpy()
                del attrs
                for k, i in enumerate(chosen):
                    comparison.setdefault(i, {})[name] = completeness(stats, k)
                    if args.comparison_token_ig:
                        comparison_tokens.setdefault(i, {})[name] = tok[k]

        if args.check:
            failures += run_checks(
                model, (species_ids, bins, mask, batch["label"]), logits, cls_rows, token_ig, primary, device,
                comparison, comparison_tokens,
            )

        lines = [
            json.dumps(build_record(i, batch, split, probs, logits, cls_rows, token_ig, primary, comparison,
                                    reasons, comparison_tokens))
            + "\n"
            for i in range(len(batch["sample_number"]))
        ]
        with args.out.open("a", encoding="utf-8") as fh:
            fh.write("".join(lines))
            fh.flush()
            os.fsync(fh.fileno())

        written += len(lines)
        elapsed = time.time() - started
        eta = elapsed / finished * (len(to_run) - finished)
        print(
            f"[batch {batch_index + 1}/{len(loader)}] {finished}/{len(to_run)} samples, {written} written | "
            f"{time.time() - batch_start:.1f}s | ETA {dt.timedelta(seconds=int(eta))} | "
            f"median |delta| {np.median(np.abs(primary['delta'])):.2e} | comparison {len(chosen)}",
            flush=True,
        )

    print(f"wrote {written} samples to {args.out}")
    if failures:
        print(f"CHECKS FAILED: {sorted(set(failures))}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
