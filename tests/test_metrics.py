"""Tests for token_source_attributor.metrics: each statistic against an independent reference
(scipy, an explicit loop over pairs, or a value worked out by hand)."""
import itertools

import numpy as np
import pytest
from scipy import stats

from token_source_attributor import metrics as M

RNG = np.random.default_rng(12345)


# ---------------------------------------------------------------- correlations
def test_pearson_matches_scipy():
    for n in (3, 10, 200):
        x, y = RNG.normal(size=n), RNG.normal(size=n)
        assert M.pearson(x, y) == pytest.approx(stats.pearsonr(x, y)[0], abs=1e-12)
    x = RNG.normal(size=50)
    assert M.pearson(x, 3 * x + 2) == pytest.approx(1.0)
    assert M.pearson(x, -x) == pytest.approx(-1.0)


def test_pearson_constant_input_is_nan():
    assert np.isnan(M.pearson(np.ones(5), np.arange(5)))
    assert np.isnan(M.pearson(np.arange(5), np.full(5, 2.0)))


def test_pearson_along_rows_with_broadcasting():
    X, y = RNG.normal(size=(4, 30)), RNG.normal(size=30)
    X[2] = 7.0                                            # a constant row gives NaN, the others are unaffected
    r = M.pearson(X, y)
    assert r.shape == (4,)
    for v in (0, 1, 3):
        assert r[v] == pytest.approx(stats.pearsonr(X[v], y)[0], abs=1e-12)
    assert np.isnan(r[2])
    assert isinstance(M.pearson(X[0], y), float)


def test_spearman_matches_scipy_including_ties():
    for n in (5, 12, 300):
        x, y = RNG.normal(size=n), RNG.normal(size=n)
        assert M.spearman(x, y) == pytest.approx(stats.spearmanr(x, y)[0], abs=1e-12)
    x, y = RNG.integers(0, 4, size=60), RNG.integers(0, 5, size=60)          # heavy ties
    assert M.spearman(x, y) == pytest.approx(stats.spearmanr(x, y)[0], abs=1e-12)
    assert M.spearman(np.arange(10), np.exp(np.arange(10))) == pytest.approx(1.0)  # any monotone map


def test_spearman_along_rows():
    X, y = RNG.normal(size=(10, 40)), RNG.normal(size=40)
    r = M.spearman(X, y)
    assert np.allclose(r, [stats.spearmanr(row, y)[0] for row in X], atol=1e-12)


def test_partial_spearman_equals_correlation_of_rank_residuals():
    n = 200
    z = RNG.normal(size=n)
    x, y = z + RNG.normal(size=n), z + RNG.normal(size=n)
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    design = np.column_stack([np.ones(n), rz])
    resid = lambda v: v - design @ np.linalg.lstsq(design, v, rcond=None)[0]
    assert M.partial_spearman(x, y, z) == pytest.approx(stats.pearsonr(resid(rx), resid(ry))[0], abs=1e-10)
    assert M.partial_spearman(x, y, z) < M.spearman(x, y)          # the shared driver z is removed


def test_partial_correlation_undefined_is_nan():
    assert np.isnan(M.partial_correlation(0.5, 1.0, 0.3))
    assert M.partial_correlation(0.5, 0.0, 0.0) == pytest.approx(0.5)
    r = M.partial_correlation(np.array([0.5, 0.2]), np.array([0.3, 1.0]), np.array([0.4, 0.1]))
    assert r[0] == pytest.approx((0.5 - 0.12) / np.sqrt((1 - 0.09) * (1 - 0.16))) and np.isnan(r[1])


def test_spearman_fisher_ci():
    lo, hi = M.spearman_fisher_ci(0.4, 103)
    half = stats.norm.ppf(0.975) * np.sqrt(1.06 / 100)                 # 95%: z = 1.95996
    assert (lo, hi) == pytest.approx((np.tanh(np.arctanh(0.4) - half), np.tanh(np.arctanh(0.4) + half)))
    assert lo < 0.4 < hi
    assert np.arctanh(hi) - np.arctanh(0.4) == pytest.approx(np.arctanh(0.4) - np.arctanh(lo))
    lo2, hi2 = M.spearman_fisher_ci(0.4, 1003)
    assert hi2 - lo2 < hi - lo


def test_spearman_fisher_ci_coverage():
    """About 95% of intervals from samples of a bivariate normal contain the population Spearman correlation."""
    rng = np.random.default_rng(0)
    r_pearson, n = 0.5, 80
    rho_pop = 6 / np.pi * np.arcsin(r_pearson / 2)
    cov = [[1, r_pearson], [r_pearson, 1]]
    hits = 0
    for _ in range(2000):
        x, y = rng.multivariate_normal([0, 0], cov, size=n).T
        lo, hi = M.spearman_fisher_ci(M.spearman(x, y), n)
        hits += lo <= rho_pop <= hi
    assert 0.93 < hits / 2000 < 0.97


def test_correlation_pvalue_matches_scipy():
    x, y = RNG.normal(size=40), RNG.normal(size=40)
    r, p = stats.pearsonr(x, y)
    assert M.correlation_pvalue(r, 40) == pytest.approx(p, rel=1e-6)


def test_fisher_mean():
    assert M.fisher_mean([0.3, 0.3, 0.3]) == pytest.approx(0.3)
    assert M.fisher_mean([0.2, -0.2]) == pytest.approx(0.0, abs=1e-12)
    assert M.fisher_mean([0.1, 0.9]) == pytest.approx(np.tanh((np.arctanh(0.1) + np.arctanh(0.9)) / 2))


# ---------------------------------------------------------------- ranks and bins
def test_ordinal_rank():
    assert M.ordinal_rank([3.0, 1.0, 2.0]).tolist() == [3, 1, 2]
    assert M.ordinal_rank([5, 1, 5, 0]).tolist() == [3, 2, 4, 1]           # ties keep input order
    assert M.ordinal_rank(-np.array([0.2, 0.9, 0.5])).tolist() == [3, 1, 2]  # rank by descending value


def test_within_sample_percentile():
    assert M.within_sample_percentile([10, 30, 20, 40]).tolist() == [0.125, 0.625, 0.375, 0.875]
    assert M.within_sample_percentile([1, 1]).tolist() == [0.5, 0.5]


def test_magnitude_bins_equal_counts_and_monotone():
    x = RNG.permutation(50).astype(float)
    b = M.magnitude_bins(x, 10)
    assert np.bincount(b).tolist() == [5] * 10
    order = np.argsort(x)
    assert np.all(np.diff(b[order]) >= 0)                       # larger values never fall in a lower bin
    assert np.bincount(M.magnitude_bins(RNG.normal(size=40), 20)).tolist() == [2] * 20


def test_magnitude_bins_ties_and_small_samples():
    b = M.magnitude_bins([1.0, 1.0, 1.0, 5.0], 10)
    assert b[0] == b[1] == b[2]                                 # equal values share a bin
    assert M.magnitude_bins([0.3, 0.1, 0.2], 10).tolist() == [8, 1, 5]
    assert M.magnitude_bins(RNG.normal(size=7), 10).max() <= 9


# ---------------------------------------------------------------- direction score D
def explicit_pair_counts(x, s, n_bins=10):
    """Reference for D: loop over every (supporting, opposing) pair of one sample that shares an |s| bin."""
    b = M.magnitude_bins(np.abs(s), n_bins)
    wins = pairs = 0.0
    for i, j in itertools.product(range(len(s)), repeat=2):
        if b[i] == b[j] and s[i] > 0 and s[j] < 0:
            wins += 1.0 if x[i] > x[j] else 0.5 if x[i] == x[j] else 0.0
            pairs += 1
    return wins, pairs


def test_direction_score_counts_match_explicit_pair_loop():
    for n in (10, 37, 120):
        for n_bins in (5, 10, 20):
            x, s = RNG.random(n), RNG.normal(size=n)
            x[:4] = x[4]                                                     # include ties in x
            wins, pairs = M.direction_score_counts(x, s, n_bins)
            assert (wins, pairs) == pytest.approx(explicit_pair_counts(x, s, n_bins))


def test_direction_score_counts_leading_axes():
    X, s = RNG.random((7, 50)), RNG.normal(size=50)
    wins, pairs = M.direction_score_counts(X, s)
    assert wins.shape == (7,)
    assert wins.tolist() == pytest.approx([explicit_pair_counts(row, s)[0] for row in X])
    assert pairs == explicit_pair_counts(X[0], s)[1]


def test_direction_score_counts_edge_cases():
    assert M.direction_score_counts(RNG.random(20), np.abs(RNG.normal(size=20))) == (0.0, 0)   # no opposing species
    s = np.array([0.0, 0.0, 1.0, -1.0])                                      # s == 0 neither supports nor opposes
    assert M.direction_score_counts(np.array([9.0, 9.0, 1.0, 0.0]), s, 2) == (1.0, 1)


def test_direction_score_matches_explicit_loop():
    xs = [RNG.random(n) for n in (15, 40, 64)]
    ss = [RNG.normal(size=len(x)) for x in xs]
    counts = np.array([explicit_pair_counts(x, s) for x, s in zip(xs, ss)])
    assert M.direction_score(xs, ss) == pytest.approx(counts[:, 0].sum() / counts[:, 1].sum())


def test_direction_score_reference_values():
    s = RNG.normal(size=200)
    assert M.direction_score([np.ones(200)], [s]) == 0.5          # constant attention: all ties
    assert M.direction_score([s], [s]) == 1.0                     # attention = s: supporting always higher
    assert M.direction_score([-s], [s]) == 0.0
    assert M.direction_score([np.abs(s)], [s]) == pytest.approx(0.5, abs=0.1)   # same bin, similar |s|


def test_mann_whitney_auc():
    x, y = RNG.normal(size=37), RNG.normal(size=23)
    explicit = ((x[:, None] > y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (37 * 23)
    assert M.mann_whitney_auc(x, y) == pytest.approx(explicit)
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    assert M.mann_whitney_auc(x, y) == pytest.approx(u / (37 * 23))
    assert M.mann_whitney_auc([1, 2, 2], [2, 0]) == pytest.approx(4 / 6)       # 3 wins, 2 ties, 1 loss
    assert np.isnan(M.mann_whitney_auc([], [1.0]))


def test_pooled_direction_score_matches_explicit_loop():
    samples = [(RNG.random(n), RNG.normal(size=n)) for n in (12, 30, 25)]
    pct = np.concatenate([M.within_sample_percentile(a) for a, _ in samples])
    abs_pct = np.concatenate([M.within_sample_percentile(np.abs(s)) for _, s in samples])
    s = np.concatenate([v for _, v in samples])
    b = M.percentile_bins(abs_pct)
    wins = pairs = 0.0
    for i, j in itertools.product(range(len(s)), repeat=2):   # pairs may come from different samples
        if b[i] == b[j] and s[i] > 0 and s[j] < 0:
            wins += 1.0 if pct[i] > pct[j] else 0.5 if pct[i] == pct[j] else 0.0
            pairs += 1
    assert M.pooled_direction_score(pct, s, abs_pct) == pytest.approx(wins / pairs)


def test_bootstrap_ratio_ci():
    num, den = np.array([2.0, 4.0, 6.0]), np.array([4.0, 8.0, 12.0])        # every sample has ratio 0.5
    assert M.bootstrap_ratio_ci(num, den, np.random.default_rng(0)) == (0.5, 0.5)
    num, den = RNG.random(300), RNG.integers(1, 5, size=300).astype(float)
    lo, hi = M.bootstrap_ratio_ci(num, den, np.random.default_rng(1))
    assert lo < num.sum() / den.sum() < hi
    assert (lo, hi) == M.bootstrap_ratio_ci(num, den, np.random.default_rng(1))   # reproducible


# ---------------------------------------------------------------- species-level and path agreement
def test_directional_consistency():
    v = np.array([0.5, 1.5, 2.0])
    assert M.directional_consistency(v.mean(), np.abs(v).mean()) == pytest.approx(1.0)
    v = np.array([1.0, -1.0, 2.0, -2.0])
    assert M.directional_consistency(v.mean(), np.abs(v).mean()) == pytest.approx(0.0)
    v = np.array([3.0, -1.0])
    assert M.directional_consistency(v.mean(), np.abs(v).mean()) == pytest.approx(0.5)
    assert np.isnan(M.directional_consistency(0.0, 0.0))
    assert M.directional_consistency(-0.0244, 1.0202) == pytest.approx(0.0239, abs=5e-5)
    V = RNG.normal(0.3, 1.0, size=(100, 8))
    c = M.directional_consistency(V.mean(0), np.abs(V).mean(0))
    assert c.shape == (8,) and np.all((c >= 0) & (c <= 1))


def test_sign_agreement():
    a = np.array([1.0, -2.0, 3.0, -0.5])
    assert M.sign_agreement(a, a) == 1.0
    assert M.sign_agreement(a, -a) == 0.0
    b = np.array([2.0, 1.0, 1.0, -0.5])                                  # second entry disagrees
    assert M.sign_agreement(a, b) == 0.75
    assert M.sign_agreement(a, b, weighted=True) == pytest.approx((3 + 4 + 1) / (3 + 3 + 4 + 1))


def test_top_k_overlap():
    a = np.array([5.0, -4.0, 3.0, 0.1, 0.2])
    b = np.array([0.0, 4.0, -9.0, 8.0, 0.0])
    assert M.top_k_overlap(a, b, 3) == 2                                 # {0, 1, 2} and {1, 2, 3}
    assert M.top_k_overlap(a, a, 10) == 5                                # k larger than n


def test_sigmoid():
    assert M.sigmoid(0.0) == 0.5
    assert M.sigmoid(1.42) == pytest.approx(1 / (1 + np.exp(-1.42)))
    assert M.sigmoid(np.array([-3.0, 3.0])).sum() == pytest.approx(1.0)
