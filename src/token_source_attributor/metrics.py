"""Statistics used in the paper's analyses. One implementation, tested in tests/test_metrics.py.

Library functions do the work wherever one computes the statistic: correlations come from
scipy.stats.pearsonr, ranks from scipy.stats.rankdata, pair counts from scipy.stats.mannwhitneyu, the normal and t
distributions from scipy.stats and the logistic function from scipy.special. What remains here is the paper's own
definitions built on top of them: the |s| bins, the direction score D, the consistency score C and the
path-agreement measures.

Conventions
- Correlations return NaN when either input is constant. They take 1-D inputs (returning a float) or arrays,
  correlating along `axis` with broadcasting, so one call can correlate several attention variants [V, n] with one
  attribution vector [n].
- Rank-based statistics use average ranks for ties.
- The support score of a species is s = pred_sign * IG: s > 0 supports the predicted class, s < 0 opposes it,
  and s == 0 does neither.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from scipy.special import expit


def _scalar_or_array(x):
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x


# ---------------------------------------------------------------- correlations
def pearson(x, y, axis: int = -1):
    """Pearson correlation along `axis` (scipy.stats.pearsonr); NaN where either input is constant."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", stats.ConstantInputWarning)
        return _scalar_or_array(stats.pearsonr(x, y, axis=axis).statistic)


def spearman(x, y, axis: int = -1):
    """Spearman correlation along `axis`: the Pearson correlation of average ranks, as scipy.stats.spearmanr
    defines it, computed this way so that it broadcasts like `pearson`."""
    return pearson(stats.rankdata(x, axis=axis), stats.rankdata(y, axis=axis), axis=axis)


def partial_correlation(r_xy, r_xz, r_yz):
    """Correlation of x and y with z held fixed, from the three pairwise correlations; NaN if undefined."""
    r_xy, r_xz, r_yz = (np.asarray(r, float) for r in (r_xy, r_xz, r_yz))
    den = np.sqrt((1 - r_xz**2) * (1 - r_yz**2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return _scalar_or_array(np.where(den > 0, (r_xy - r_xz * r_yz) / den, np.nan))


def partial_spearman(x, y, z):
    """Spearman correlation of x and y given z."""
    return partial_correlation(spearman(x, y), spearman(x, z), spearman(y, z))


def spearman_fisher_ci(rho: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Interval for a Spearman correlation from n pairs: Fisher z transform with variance 1.06 / (n - 3)
    (Fieller, Hartley and Pearson, 1957)."""
    half = stats.norm.ppf(0.5 + level / 2) * np.sqrt(1.06 / (n - 3))
    centre = np.arctanh(rho)
    return float(np.tanh(centre - half)), float(np.tanh(centre + half))


def correlation_pvalue(r, n):
    """Two-sided p-value for a correlation coefficient from n pairs (t distribution with n - 2 df)."""
    r = np.clip(np.asarray(r, float), -0.999999, 0.999999)
    n = np.asarray(n, float)
    return _scalar_or_array(2 * stats.t.sf(np.abs(r) * np.sqrt((n - 2) / (1 - r**2)), n - 2))


def fisher_mean(r) -> float:
    """Mean of correlations taken in Fisher z space (each clipped to +-0.999)."""
    return float(np.tanh(np.mean(np.arctanh(np.clip(np.asarray(r, float), -0.999, 0.999)))))


# ---------------------------------------------------------------- ranks and bins
def ordinal_rank(key) -> np.ndarray:
    """Rank 1 for the smallest key, n for the largest; equal keys keep their input order."""
    return stats.rankdata(key, method="ordinal").astype(int)


def within_sample_percentile(x) -> np.ndarray:
    """(rank - 1/2) / n with average ranks: where each value sits within its own sample, in (0, 1)."""
    x = np.asarray(x)
    return (stats.rankdata(x) - 0.5) / len(x)


def percentile_bins(pct, n_bins: int = 10) -> np.ndarray:
    """Bin k holds percentiles in [k / n_bins, (k + 1) / n_bins)."""
    return np.minimum((np.asarray(pct) * n_bins).astype(int), n_bins - 1)


def magnitude_bins(values, n_bins: int = 10) -> np.ndarray:
    """Equal-count bins of one sample's values by within-sample rank (pass |s| for attribution magnitude)."""
    return percentile_bins(within_sample_percentile(values), n_bins)


# ---------------------------------------------------------------- direction score D
def mann_whitney_auc(pos, neg) -> float:
    """P(an element of pos exceeds an element of neg), ties one half: the Mann-Whitney U statistic of pos
    divided by len(pos) * len(neg). NaN if either group is empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(stats.mannwhitneyu(pos, neg, method="asymptotic").statistic / (len(pos) * len(neg)))


def direction_score_counts(x, s, n_bins: int = 10):
    """(wins, pairs) of one sample for D. Pairs are every supporting (s > 0) and opposing (s < 0) species that
    share an |s| bin; a pair is a win when the supporting species has the larger x, a tie counts one half.
    Per bin, the number of wins is the Mann-Whitney U statistic of the supporting species' x.
    x may carry leading axes [..., n] (several attention variants or shuffles); wins then has shape [...]."""
    x, s = np.asarray(x, float), np.asarray(s, float)
    bins = magnitude_bins(np.abs(s), n_bins)
    wins, pairs = np.zeros(x.shape[:-1]), 0
    for k in range(n_bins):
        pos, neg = (bins == k) & (s > 0), (bins == k) & (s < 0)
        if pos.any() and neg.any():
            wins = wins + stats.mannwhitneyu(x[..., pos], x[..., neg], axis=-1, method="asymptotic").statistic
            pairs += int(pos.sum() * neg.sum())
    return _scalar_or_array(wins), pairs


def direction_score(x_per_sample, s_per_sample, n_bins: int = 10) -> float:
    """D: the probability that, of two species from the same sample and the same |s| bin, the supporting one has
    the larger x (attention), ties one half, pooling pairs over samples. 0.5 means no preference."""
    wins = pairs = 0.0
    for x, s in zip(x_per_sample, s_per_sample, strict=True):
        w, p = direction_score_counts(x, s, n_bins)
        wins, pairs = wins + w, pairs + p
    return wins / pairs if pairs else float("nan")


def pooled_direction_score(attn_pct, s, abs_s_pct, n_bins: int = 10) -> float:
    """Earlier variant of D: species from many samples are pooled, each carrying its within-sample attention
    percentile and |s| percentile, and pairs are formed across samples within each |s| percentile bin."""
    attn_pct, s = np.asarray(attn_pct, float), np.asarray(s, float)
    bins = percentile_bins(abs_s_pct, n_bins)
    wins = pairs = 0.0
    for k in range(n_bins):
        pos, neg = attn_pct[(bins == k) & (s > 0)], attn_pct[(bins == k) & (s < 0)]
        if len(pos) and len(neg):
            wins += stats.mannwhitneyu(pos, neg, method="asymptotic").statistic
            pairs += len(pos) * len(neg)
    return wins / pairs if pairs else float("nan")


def bootstrap_ratio_ci(num, den, rng: np.random.Generator, n_boot: int = 2000, level: float = 0.95):
    """Percentile bootstrap interval of sum(num) / sum(den), resampling samples (entries) with replacement.
    Resamples are drawn as rng.integers(0, n, size=(n_boot, n)), the draws behind the published intervals."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng.integers(0, len(den), size=(n_boot, len(den)))
    boot = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(boot, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


# ---------------------------------------------------------------- species-level and path agreement
def directional_consistency(mean, mean_abs):
    """C = |E[a]| / E[|a|] in [0, 1]: 1 when every contribution has the same sign, near 0 when opposing
    contributions cancel. NaN where E[|a|] = 0, for which C is undefined."""
    mean, mean_abs = np.asarray(mean, float), np.asarray(mean_abs, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _scalar_or_array(np.where(mean_abs > 0, np.abs(mean) / mean_abs, np.nan))


def sign_agreement(a, b, weighted: bool = False) -> float:
    """Share of entries on which a and b have the same sign; with weighted=True, each entry counts |a| + |b|."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    same = np.sign(a) == np.sign(b)
    w = np.abs(a) + np.abs(b) if weighted else None
    if weighted and w.sum() == 0:
        return float("nan")
    return float(np.average(same, weights=w))


def top_k_overlap(a, b, k: int = 10) -> int:
    """Number of entries shared by the k largest |a| and the k largest |b|."""
    top = lambda v: np.argsort(-np.abs(np.asarray(v, float)), kind="stable")[:k]
    return int(np.intersect1d(top(a), top(b)).size)


def sigmoid(x):
    """Logistic function (scipy.special.expit): the probability of the positive class for a logit margin x."""
    return _scalar_or_array(expit(np.asarray(x, float)))
