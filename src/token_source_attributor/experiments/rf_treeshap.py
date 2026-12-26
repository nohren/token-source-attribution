"""
Random Forest + TreeSHAP on the same data and split as the transformer classifier.

Features
    The 1,662 binned abundances, exactly the input the transformer sees, in token
    order (column j is token j + 1 after <cls>).

Split
    The transformer's 90/10 random_split (seed 42), reproduced; the forest is fit
    on the training split only.

Model selection
    RandomForestClassifier, hyperparameters chosen by out-of-bag ROC AUC on the
    training split (no validation sample is used for selection).

Evaluation
    Accuracy, balanced accuracy and ROC AUC on the validation split. With
    --transformer-jsonl, the transformer's numbers on the same samples, from the
    per-sample file written by attn_ig_per_sample.py.

TreeSHAP (class IBD, probability scale), two references
    path_dependent   shap.TreeExplainer default: explains f(x) - E[f(X)] under the
                     training distribution. Absent species can get nonzero values.
    zero_background  interventional TreeSHAP with one all-absent background sample:
                     explains f(x) - f(empty). This is the reference of IG with the
                     S+A0 baseline, so absent species get exactly 0 and deleting a
                     species (bin -> 0) moves it to its reference.

Output
    <out_dir>/rf_treeshap.npz   per-sample arrays (see keys below)
    <out_dir>/rf_metrics.json   selection, metrics, config
    <out_dir>/rf_model.joblib   the fitted forest (for the deletion test)

Usage (from the repo root)
    python -m token_source_attributor.experiments.rf_treeshap --out-dir results/rf \\
        --transformer-jsonl results/attn_ig_per_sample.jsonl
    SHAP for every sample instead of the validation split only: --shap-split all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from token_source_attributor.data.dataset import BinnedMicrobiomeClassificationDataset
from token_source_attributor.experiments.attn_ig_per_sample import (
    DEFAULT_DATASET,
    reproduce_train_val_split,
)

GRID = [
    {"max_features": mf, "min_samples_leaf": leaf}
    for mf in ("sqrt", 0.05, 0.1, 0.2)
    for leaf in (1, 3)
]


def metrics(labels, prob_ibd):
    pred = (prob_ibd >= 0.5).astype(int)
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "roc_auc": float(roc_auc_score(labels, prob_ibd)),
    }


def transformer_predictions(path):
    """sample_number -> (label, prob_ibd) from the per-sample jsonl."""
    out = {}
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("record_type") == "sample":
                out[d["sample_number"]] = (d["label"], d["prob_ibd"])
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--transformer-jsonl", type=Path, default=None,
                        help="per-sample jsonl from attn_ig_per_sample.py, for the side-by-side metrics")
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--shap-split", choices=("val", "all"), default="val",
                        help="samples to explain: the validation split (default) or every sample")
    parser.add_argument("--limit-shap", type=int, default=None, help="only the first N samples to explain (smoke test)")
    return parser.parse_args(argv)


def main(argv=None):
    import shap  # imported here so the rest of the package does not depend on shap

    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dataset = BinnedMicrobiomeClassificationDataset(path=args.dataset)
    X = dataset.df[dataset.species_cols].to_numpy(dtype=np.float32)
    y = dataset.df["Label"].to_numpy(dtype=int)
    split = np.array(reproduce_train_val_split(len(dataset)))
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    print(f"{X.shape[0]} samples x {X.shape[1]} species | train {len(train)} | val {len(val)}", flush=True)

    # ---- model selection by out-of-bag ROC AUC on the training split
    selection = []
    for params in GRID:
        start = time.time()
        rf = RandomForestClassifier(n_estimators=args.n_estimators, oob_score=True, random_state=args.seed,
                                    n_jobs=args.n_jobs, **params)
        rf.fit(X[train], y[train])
        oob_auc = roc_auc_score(y[train], rf.oob_decision_function_[:, 1])
        selection.append({**params, "oob_roc_auc": float(oob_auc), "oob_accuracy": float(rf.oob_score_)})
        print(f"  {params} oob AUROC {oob_auc:.4f} acc {rf.oob_score_:.4f} ({time.time() - start:.0f}s)", flush=True)
    best = max(selection, key=lambda r: r["oob_roc_auc"])
    best_params = {k: best[k] for k in ("max_features", "min_samples_leaf")}
    print(f"selected {best_params}", flush=True)

    rf = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.seed, n_jobs=args.n_jobs,
                                **best_params)
    rf.fit(X[train], y[train])
    prob_all = rf.predict_proba(X)[:, 1]

    report = {
        "dataset_path": args.dataset,
        "features": "binned abundance per species, token order",
        "split": {"n_train": int(len(train)), "n_val": int(len(val)), "method": "random_split 90/10 seed 42"},
        "n_estimators": args.n_estimators,
        "seed": args.seed,
        "grid": selection,
        "selected": best_params,
        "rf_val": metrics(y[val], prob_all[val]),
        "rf_train": metrics(y[train], prob_all[train]),
    }
    if args.transformer_jsonl:
        tp = transformer_predictions(args.transformer_jsonl)
        have = np.array([i for i in val if i in tp])
        t_prob = np.array([tp[i][1] for i in have])
        assert all(tp[i][0] == y[i] for i in have), "labels differ between the jsonl and the dataset"
        report["transformer_val"] = metrics(y[have], t_prob)
        report["rf_val_same_samples"] = metrics(y[have], prob_all[have])
        report["agreement_val"] = float(((t_prob >= 0.5) == (prob_all[have] >= 0.5)).mean())
    print(json.dumps({k: report[k] for k in report if k.endswith("val") or k.startswith("agreement")}, indent=2), flush=True)

    # ---- TreeSHAP for the IBD probability
    explain = val if args.shap_split == "val" else np.arange(len(y))
    if args.limit_shap is not None:
        explain = explain[: args.limit_shap]
    Xe = X[explain]

    def ibd(values):
        values = np.asarray(values)
        return values[..., 1] if values.ndim == 3 else values  # [n, F, classes] -> class 1

    start = time.time()
    path_explainer = shap.TreeExplainer(rf)
    shap_path = ibd(path_explainer.shap_values(Xe, check_additivity=False)).astype(np.float32)
    base_path = float(np.atleast_1d(path_explainer.expected_value)[-1])
    print(f"path-dependent TreeSHAP: {time.time() - start:.0f}s", flush=True)

    start = time.time()
    zero_explainer = shap.TreeExplainer(rf, data=np.zeros((1, X.shape[1]), dtype=np.float32),
                                        feature_perturbation="interventional", model_output="probability")
    shap_zero = ibd(zero_explainer.shap_values(Xe, check_additivity=False)).astype(np.float32)
    base_zero = float(np.atleast_1d(zero_explainer.expected_value)[-1])
    print(f"zero-background TreeSHAP: {time.time() - start:.0f}s", flush=True)

    # additivity: base + sum(phi) = f(x)
    prob_e = prob_all[explain]
    report["shap"] = {
        "split": args.shap_split,
        "n_explained": int(len(explain)),
        "path_dependent": {"base_value": base_path,
                           "max_additivity_error": float(np.abs(base_path + shap_path.sum(1) - prob_e).max())},
        "zero_background": {"base_value": base_zero,
                            "f_empty": float(rf.predict_proba(np.zeros((1, X.shape[1]), dtype=np.float32))[0, 1]),
                            "max_additivity_error": float(np.abs(base_zero + shap_zero.sum(1) - prob_e).max()),
                            "max_abs_on_absent": float(np.abs(shap_zero[Xe == 0]).max(initial=0.0))},
    }
    print(json.dumps(report["shap"], indent=2))

    np.savez_compressed(
        args.out_dir / "rf_treeshap.npz",
        sample_number=explain,                      # dataset row index, = sample_number in the jsonl
        label=y[explain],
        split=split[explain],
        abundance_bin=X[explain].astype(np.int16),
        rf_prob_ibd=prob_e.astype(np.float32),
        shap_path_dependent=shap_path,              # [n, 1662], IBD probability scale
        shap_zero_background=shap_zero,             # [n, 1662], IBD probability scale
        species=np.array(dataset.species_cols),
    )
    (args.out_dir / "rf_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    joblib.dump(rf, args.out_dir / "rf_model.joblib", compress=3)
    print(f"wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
