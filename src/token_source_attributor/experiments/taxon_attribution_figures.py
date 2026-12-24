"""Species-level comparison of transformer IG and forest TreeSHAP (paper Section 5.4, Figures 6 and 7).

Populations:
  attribution   the validation samples that the transformer classifies correctly (TP and TN). Per-sample IG and
                TreeSHAP, species eligibility (present in at least MIN_PREVALENCE of these samples), mean and mean
                absolute attribution, directional consistency and IG-TreeSHAP agreement all use these samples.
  prevalence    all samples of the supervised training split, by true label: the samples the forest was fit on.

Directional consistency (magnitude-weighted) of species i under one attribution method:
    C_i = |E[a_i]| / E[|a_i|]
with a_i the signed attribution and expectations over the validation samples containing species i. C_i = 1 when all
contributions share one sign and approaches 0 as contributions of opposite sign cancel. It is undefined when
E[|a_i|] = 0; such species are excluded from consistency statistics and selections.

Figure 6: each model's TOP_PER_DIRECTION species with the most negative (healthy) and most positive (IBD) mean
attribution. Figure 7: each model's TOP_HETEROGENEOUS species with the largest mean absolute attribution among those
with C_i <= MAX_CONSISTENCY, a descriptive threshold. Both figures share panels, row height and, within each
attribution method, axis limits.

Inputs are the outputs of attn_ig_per_sample.py (IG) and rf_treeshap.py (TreeSHAP). Run from the repository root:
    python src/token_source_attributor/experiments/taxon_attribution_figures.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
from scipy.stats import rankdata

MIN_PREVALENCE = 0.05
TOP_PER_DIRECTION = 10
TOP_HETEROGENEOUS = 5
MAX_CONSISTENCY = 0.30
MIN_BOX = 5                     # a class with fewer present samples is drawn as points
MODELS = ("transformer", "forest")
PHENO = {0: ("healthy", "#257de0"), 1: ("IBD", "#f47230")}
INK, INK_2, GRID_GRAY, LINK_GRAY = "#191919", "#666666", "#e6e6e6", "#cfcfcf"
LINEAR_WIDTH = {"transformer": 2.0, "forest": 0.05}          # asinh axes: linear within about this, log beyond
TICKS = {"transformer": [-20, -5, 0, 5, 20], "forest": [-0.5, -0.1, 0, 0.1, 0.5]}
ROW_H = 0.14                                                  # inches per row, the same in both figures
FIG_W = 5.5                                                   # the paper's text width, in inches


# ---------------------------------------------------------------- data
def load(attn_ig_path: Path, rf_npz_path: Path) -> dict:
    rf = np.load(rf_npz_path)
    with attn_ig_path.open() as fh:
        assert json.loads(fh.readline())["record_type"] == "run_metadata"
        records = {r["sample_number"]: r for r in map(json.loads, fh)}
    numbers = rf["sample_number"]
    outcome = np.array([records[int(n)]["prediction_type"] for n in numbers])
    use = np.isin(outcome, ["true_positive", "true_negative"]) & (rf["split"] == "val")
    present = rf["abundance_bin"][use] > 0
    shap = rf["shap_zero_background"][use].astype(float)
    ig = np.zeros_like(shap)
    for row, n in enumerate(numbers[use]):
        t = records[int(n)]["tokens"]
        ig[row, t["token_index"]] = t["ig"]
    # both attributions are relative to the empty sample, so an absent species gets exactly 0 from each
    assert not np.any((ig != 0) & ~present) and not np.any((shap != 0) & ~present)
    train = rf["split"] == "train"
    return {
        "label": rf["label"][use], "present": present, "abundance": rf["abundance_bin"][use],
        "attr": {"transformer": ig, "forest": shap},
        "train_present": rf["abundance_bin"][train] > 0, "train_label": rf["label"][train],
        "name": np.array([s.split("|")[-1].removeprefix("s__").replace("_", " ") for s in rf["species"]]),
    }


def species_statistics(d: dict) -> dict:
    n_samples = len(d["label"])
    n_present = d["present"].sum(axis=0)
    eligible = n_present >= MIN_PREVALENCE * n_samples
    denom = np.maximum(n_present, 1)
    s = {"n_samples": n_samples, "n_present": n_present, "eligible": eligible, "mean": {}, "mean_abs": {},
         "consistency": {}, "dir_rank": {}, "abs_rank": {}}
    for m, A in d["attr"].items():
        mean = np.where(eligible, A.sum(axis=0) / denom, np.nan)
        mean_abs = np.where(eligible, np.abs(A).sum(axis=0) / denom, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            s["consistency"][m] = np.where(mean_abs > 0, np.abs(mean) / mean_abs, np.nan)   # undefined if E|a| = 0
        s["mean"][m], s["mean_abs"][m] = mean, mean_abs
        for d_name, key in (("healthy", mean), ("IBD", -mean)):       # rank 1 = most negative / most positive
            s["dir_rank"][(m, d_name)] = _rank(np.where(eligible, key, np.inf))
        s["abs_rank"][m] = _rank(np.where(eligible, -mean_abs, np.inf))
    s["train_prevalence"] = {lab: d["train_present"][d["train_label"] == lab].mean(axis=0) for lab in (0, 1)}
    return s


def _rank(key: np.ndarray) -> np.ndarray:
    r = np.empty(len(key), int)
    r[np.argsort(key, kind="stable")] = np.arange(1, len(key) + 1)
    return r


def pair_statistics(d: dict, i: int) -> dict:
    """Spearman between IG and TreeSHAP over the samples containing species i, and the partial one given abundance."""
    p = d["present"][:, i]
    x, y, z = (rankdata(v) for v in (d["attr"]["transformer"][p, i], d["attr"]["forest"][p, i], d["abundance"][p, i]))
    rxy, rxz, ryz = _pearson(x, y), _pearson(x, z), _pearson(y, z)
    n = int(p.sum())
    half = 1.96 * 1.06 / np.sqrt(n - 3)                 # Fisher z interval with the Spearman variance factor
    return {"n": n, "rho": rxy, "ci": (np.tanh(np.arctanh(rxy) - half), np.tanh(np.arctanh(rxy) + half)),
            "partial": (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))}


def _pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return (a * b).sum() / den if den > 0 else np.nan


# ---------------------------------------------------------------- selections
def directional_groups(s: dict) -> tuple[dict, dict]:
    """Figure 6: each model's strongest species per direction, grouped by direction and by which models list them."""
    listed = {}
    for m in MODELS:
        for direction in ("healthy", "IBD"):
            for i in np.argsort(s["dir_rank"][(m, direction)])[:TOP_PER_DIRECTION]:
                listed.setdefault(int(i), {})[m] = direction
    groups = {}
    for i, by_model in listed.items():
        directions = set(by_model.values())
        if len(directions) > 1:
            g = "Opposite directions in the two models"
        else:
            direction = directions.pop()
            who = "both models" if len(by_model) == 2 else f"{next(iter(by_model))} only"
            g = f"{direction[0].upper() + direction[1:]}, {who}"
        groups.setdefault(g, []).append(i)
    order = [f"{d_name}, {who}" for d_name in ("Healthy", "IBD") for who in ("both models", "transformer only",
                                                                            "forest only")]
    order.append("Opposite directions in the two models")
    for members in groups.values():
        members.sort(key=lambda i: sum(s["dir_rank"][(m, c)][i] for m, c in listed[i].items()))
    return {g: groups[g] for g in order if g in groups}, listed


def heterogeneous_groups(s: dict) -> tuple[dict, dict]:
    """Figure 7: each model's largest mean |attribution| among species with C_i <= MAX_CONSISTENCY."""
    listed = {}
    for m in MODELS:
        candidates = [int(i) for i in np.argsort(s["abs_rank"][m])
                      if s["eligible"][i] and s["consistency"][m][i] <= MAX_CONSISTENCY]   # NaN (undefined) fails
        for i in candidates[:TOP_HETEROGENEOUS]:
            listed.setdefault(i, set()).add(m)
    groups = {}
    for i, models in listed.items():
        who = "both models" if len(models) == 2 else f"{next(iter(models))} only"
        groups.setdefault(f"Heterogeneous, {who}", []).append(i)
    for members in groups.values():
        members.sort(key=lambda i: min(s["abs_rank"][m][i] for m in listed[i]))
    order = [f"Heterogeneous, {w}" for w in ("both models", "transformer only", "forest only")]
    return {g: groups[g] for g in order if g in groups}, listed


# ---------------------------------------------------------------- figure
def axis_extent(d: dict, species: list[int]) -> dict:
    """Largest |5th or 95th percentile| per model over the species shown, so both figures share axis limits."""
    out = {}
    for m, A in d["attr"].items():
        e = 0.0
        for i in species:
            for lab in (0, 1):
                v = A[(d["label"] == lab) & d["present"][:, i], i]
                if len(v) >= MIN_BOX:
                    e = max(e, *np.abs(np.percentile(v, [5, 95])))
                elif len(v):
                    e = max(e, np.abs(v).max())
        out[m] = 1.12 * e
    return out


def draw(d: dict, s: dict, groups: dict, rank_label, extent: dict, pair: dict, out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.3,
                         "axes.labelsize": 6.6, "xtick.labelsize": 6.1, "ytick.labelsize": 6.6})
    rows = [row for g, members in groups.items() for row in [("header", g)] + [("taxon", i) for i in members]]
    n_rows = len(rows)
    top_in, bottom_in = 0.78, 0.5
    fig_h = ROW_H * n_rows + top_in + bottom_in
    fig, axes = plt.subplots(1, 5, figsize=(FIG_W, fig_h), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 0.5, 0.5, 0.5], "wspace": 0.22})
    label, present = d["label"], d["present"]

    for ax, m in zip(axes[:2], MODELS):
        A = d["attr"][m]
        for y, (kind, i) in enumerate(rows):
            if kind != "taxon":
                continue
            for lab, dy in ((0, -0.2), (1, 0.2)):
                color = PHENO[lab][1]
                v = A[(label == lab) & present[:, i], i]
                if len(v) >= MIN_BOX:
                    bp = ax.boxplot(v, vert=False, positions=[y + dy], widths=0.32, whis=(5, 95), showfliers=False,
                                    patch_artist=True, manage_ticks=False)
                    for box in bp["boxes"]:
                        box.set(facecolor=color, alpha=0.4, edgecolor=color, linewidth=0.7)
                    for part in bp["whiskers"] + bp["caps"]:
                        part.set(color=color, linewidth=0.7)
                    for med in bp["medians"]:
                        med.set(color=INK, linewidth=1.0)
                elif len(v):
                    ax.scatter(v, np.full(len(v), y + dy), s=5, color=color, zorder=3, linewidths=0)
            text, bold = rank_label(i, m)
            ax.text(0.995, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.5,
                    color=INK if bold else INK_2, fontweight="bold" if bold else "normal")
        lim = extent[m]
        ax.set_xscale("asinh", linear_width=LINEAR_WIDTH[m])
        ax.set_xlim(-lim, 2.1 * lim)                  # room on the right for the rank labels
        ticks = [t for t in TICKS[m] if abs(t) <= lim]
        ax.set_xticks(ticks, [f"{t:g}".replace("-", "\u2212") for t in ticks])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.axvline(0, color=INK, linewidth=0.6)
    axes[0].set_xlabel("IG (logit margin)\n\u2190 healthy \u00b7 IBD \u2192")
    axes[1].set_xlabel("TreeSHAP (P(IBD))\n\u2190 healthy \u00b7 IBD \u2192")
    axes[0].set_title("Transformer: IG", loc="left")
    axes[1].set_title("Forest: TreeSHAP", loc="left")

    ax = axes[2]
    ax.axvspan(0, MAX_CONSISTENCY, color="#f1f1f1", zorder=0, linewidth=0)
    for y, (kind, i) in enumerate(rows):
        if kind == "taxon":
            c = [s["consistency"][m][i] for m in MODELS]
            ax.plot(c, [y, y], color=LINK_GRAY, linewidth=1.2, zorder=1)
            ax.scatter(c[0], y, s=11, marker="s", color=INK, zorder=3, linewidths=0)
            ax.scatter(c[1], y, s=11, marker="s", facecolors="white", edgecolors=INK, linewidths=0.7, zorder=3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0, 0.3, 1], ["0", "0.3", "1"])
    ax.set_xlabel("$C_i$")
    ax.set_title("Consistency", loc="left", fontsize=6.6)

    ax = axes[3]
    for y, (kind, i) in enumerate(rows):
        if kind == "taxon":
            prev = [s["train_prevalence"][lab][i] for lab in (0, 1)]
            ax.plot(prev, [y, y], color=LINK_GRAY, linewidth=1.2, zorder=1)
            for lab, p in zip((0, 1), prev):
                ax.scatter(p, y, s=11, color=PHENO[lab][1], edgecolors="white", linewidths=0.4, zorder=2)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_xlabel("% of training\nsamples")
    ax.set_title("Training\nprevalence", loc="left", fontsize=6.6)

    ax = axes[4]
    for y, (kind, i) in enumerate(rows):
        if kind == "taxon":
            ps = pair[i]
            ax.plot(ps["ci"], [y, y], color=INK, linewidth=0.8, zorder=2)
            ax.scatter(ps["rho"], y, s=10, color=INK, zorder=3, linewidths=0)
            ax.scatter(ps["partial"], y, s=10, facecolors="white", edgecolors=INK, linewidths=0.7, zorder=3)
    ax.axvline(0, color=INK, linewidth=0.6)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, 0, 1], ["\u22121", "0", "1"])
    ax.set_xlabel("Spearman \u03c1\n(IG, TreeSHAP)")
    ax.set_title("Agreement", loc="left", fontsize=6.6)

    # species names right-aligned as tick labels; group headers left-aligned from the figure edge, over the empty row
    axes[0].set_yticks(range(n_rows), ["" if kind == "header" else d["name"][i] for kind, i in rows])
    for tick in axes[0].get_yticklabels():
        tick.set_fontstyle("italic")
    header_tf = mtransforms.blended_transform_factory(fig.transFigure, axes[0].transData)
    for y, (kind, g) in enumerate(rows):
        if kind == "header":
            axes[0].text(0.012, y, g, transform=header_tf, ha="left", va="center", fontsize=6.6, fontweight="bold")
    axes[0].set_ylim(n_rows - 0.5, -0.6)
    for ax in axes:
        for y, (kind, _) in enumerate(rows):
            if kind == "header" and y > 0:
                ax.axhline(y - 0.5, color=GRID_GRAY, linewidth=0.8)
        ax.grid(axis="x", color=GRID_GRAY, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, width=0.6, pad=1.5)

    n_val = {lab: int((label == lab).sum()) for lab in (0, 1)}
    fig.text(0.012, 1 - 0.06 / fig_h, f"Attributions, consistency, agreement: {len(label):,} validation samples"
             f"   \u00b7   Training prevalence: {len(d['train_label']):,} training samples", ha="left", va="top",
             fontsize=6.3, color=INK_2)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.6, edgecolor=c) for _, c in PHENO.values()]
    handles += [Line2D([], [], marker="s", linestyle="", color=INK, markersize=3.2),
                Line2D([], [], marker="s", linestyle="", markerfacecolor="white", markeredgecolor=INK,
                       markersize=3.2),
                Line2D([], [], marker="o", linestyle="", color=INK, markersize=3.2),
                Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK,
                       markersize=3.2)]
    names = [f"{PHENO[lab][0]} (validation n = {n_val[lab]})" for lab in (0, 1)]
    names += ["$C_i$, IG", "$C_i$, TreeSHAP", "\u03c1 (95% interval)", "\u03c1 at fixed abundance"]
    fig.legend(handles, names, loc="upper left", ncol=3, frameon=False, fontsize=6.3,
               bbox_to_anchor=(0.006, 1 - 0.17 / fig_h), handlelength=1.2, columnspacing=1.2, handletextpad=0.4)
    fig.subplots_adjust(left=0.27, right=0.975, top=1 - top_in / fig_h, bottom=bottom_in / fig_h)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- statistics
def prevalence_agreement(s: dict) -> dict:
    """Share of eligible species whose mean attribution favors the class in which they are more prevalent in training."""
    e = s["eligible"]
    diff = s["train_prevalence"][1] - s["train_prevalence"][0]
    out = {"n_species": int(e.sum()), "ties": int((diff[e] == 0).sum())}
    for m in MODELS:
        mean = s["mean"][m][e]
        out[f"{m}_zero_mean"] = int((mean == 0).sum())
        out[m] = float((np.sign(mean) == np.sign(diff[e])).mean())
    return out


def consistency_summary(s: dict, het_listed: dict) -> dict:
    e = s["eligible"]
    out = {"max_consistency": MAX_CONSISTENCY}
    for m in MODELS:
        c = s["consistency"][m][e]
        defined = ~np.isnan(c)
        chosen = sorted((i for i, ms in het_listed.items() if m in ms), key=lambda i: s["abs_rank"][m][i])
        out[m] = {"undefined": int((~defined).sum()), "n_defined": int(defined.sum()),
                  "median": float(np.median(c[defined])), "n_at_most_threshold": int((c[defined] <= MAX_CONSISTENCY).sum()),
                  "selected": [{"species": None, "abs_rank": int(s["abs_rank"][m][i]),
                                "consistency": float(s["consistency"][m][i]), "mean_abs": float(s["mean_abs"][m][i]),
                                "index": i} for i in chosen]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--attn-ig", type=Path, default=Path("results/results_two/attn_ig_per_sample.jsonl"))
    ap.add_argument("--rf-npz", type=Path, default=Path("results/results_two/rf/rf_treeshap.npz"))
    ap.add_argument("--fig-dir", type=Path, default=Path("arxiv/images"))
    ap.add_argument("--stats", type=Path, default=Path("results/results_two/taxon_attribution_stats.json"))
    args = ap.parse_args()

    d = load(args.attn_ig, args.rf_npz)
    s = species_statistics(d)
    dir_groups, dir_listed = directional_groups(s)
    het_groups, het_listed = heterogeneous_groups(s)
    shown = list(dir_listed) + [i for i in het_listed if i not in dir_listed]
    pair = {i: pair_statistics(d, i) for i in shown}
    extent = axis_extent(d, shown)                    # shared by both figures, per attribution method

    def directional_label(i, m):
        direction = "healthy" if s["mean"][m][i] < 0 else "IBD"
        return f"{'H' if direction == 'healthy' else 'I'} #{s['dir_rank'][(m, direction)][i]}", m in dir_listed[i]

    def magnitude_label(i, m):
        return f"|a| #{s['abs_rank'][m][i]}", m in het_listed[i]

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    draw(d, s, dir_groups, directional_label, extent, pair, args.fig_dir / "taxon_attribution_boxes.png")
    draw(d, s, het_groups, magnitude_label, extent, pair, args.fig_dir / "taxon_heterogeneous_boxes.png")

    def describe(i):
        p = d["present"][:, i]
        out = {"species": str(d["name"][i]), "n_present_val": int(p.sum()),
               "train_prevalence_healthy": float(s["train_prevalence"][0][i]),
               "train_prevalence_IBD": float(s["train_prevalence"][1][i]),
               "rho_ig_shap": float(pair[i]["rho"]), "rho_ig_shap_given_abundance": float(pair[i]["partial"])}
        for m in MODELS:
            direction = "healthy" if s["mean"][m][i] < 0 else "IBD"
            out[m] = {"mean": float(s["mean"][m][i]), "mean_abs": float(s["mean_abs"][m][i]),
                      "consistency": float(s["consistency"][m][i]), "direction": direction,
                      "direction_rank": int(s["dir_rank"][(m, direction)][i]), "abs_rank": int(s["abs_rank"][m][i])}
        return out

    cons = consistency_summary(s, het_listed)
    for m in MODELS:
        for entry in cons[m]["selected"]:
            entry["species"] = str(d["name"][entry.pop("index")])
    stats = {
        "populations": {
            "validation_correct": {"n": int(len(d["label"])), "healthy": int((d["label"] == 0).sum()),
                                   "IBD": int((d["label"] == 1).sum())},
            "training": {"n": int(len(d["train_label"])), "healthy": int((d["train_label"] == 0).sum()),
                         "IBD": int((d["train_label"] == 1).sum())},
        },
        "min_prevalence_validation": MIN_PREVALENCE, "n_eligible_species": int(s["eligible"].sum()),
        "prevalence_agreement_training": prevalence_agreement(s),
        "consistency": cons,
        "figure6": {g: [str(d["name"][i]) for i in members] for g, members in dir_groups.items()},
        "figure7": {g: [str(d["name"][i]) for i in members] for g, members in het_groups.items()},
        "axis_limits": {m: float(v) for m, v in extent.items()},
        "species": {str(d["name"][i]): describe(i) for i in shown},
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2) + "\n")
    pa, c = stats["prevalence_agreement_training"], stats["consistency"]
    print(f"{stats['populations']} | {stats['n_eligible_species']} eligible species")
    print(f"prevalence agreement (training): TreeSHAP {pa['forest']:.1%}, IG {pa['transformer']:.1%} "
          f"(ties {pa['ties']}, zero means {pa['forest_zero_mean']}/{pa['transformer_zero_mean']})")
    for m in MODELS:
        top = c[m]["selected"][0]
        print(f"{m}: C undefined {c[m]['undefined']}, median C {c[m]['median']:.2f}, C <= {MAX_CONSISTENCY}: "
              f"{c[m]['n_at_most_threshold']}/{c[m]['n_defined']}; strongest heterogeneous {top['species']} "
              f"(|a| rank {top['abs_rank']})")
    print(f"figure 6: {sum(map(len, dir_groups.values()))} species; figure 7: {sum(map(len, het_groups.values()))}")
    print(f"wrote {args.fig_dir / 'taxon_attribution_boxes.png'}, {args.fig_dir / 'taxon_heterogeneous_boxes.png'}, "
          f"{args.stats}")


if __name__ == "__main__":
    main()
