"""Exact paired tests, effect sizes, and intervals for small ordinal samples (CRAFT revision)."""
import numpy as np
from scipy import stats

SEED = 20261124
B = 20000


def signed_rank_exact(diff, zero_method="pratt"):
    """Two-sided exact Wilcoxon signed-rank test by full enumeration of sign assignments.

    Ties in |d| take mid-ranks. With zero_method="pratt" zero differences are ranked with the
    others and then dropped (Pratt, 1959); with "wilcox" they are dropped before ranking.
    Returns counts, rank sums, the exact p-value, and the matched-pairs rank-biserial correlation.
    """
    d = np.asarray(diff, float)
    d = d[~np.isnan(d)]
    n_all, n_zero = len(d), int((d == 0).sum())
    if zero_method == "pratt":
        r = stats.rankdata(np.abs(d))
        keep = d != 0
        r, s = r[keep], np.sign(d[keep])
    else:
        d2 = d[d != 0]
        r, s = stats.rankdata(np.abs(d2)), np.sign(d2)
    if len(r) == 0:
        return dict(n=n_all, n_zero=n_zero, n_pos=0, n_neg=0, Wplus=0.0, Wminus=0.0, p=1.0, r_rb=0.0)
    wplus, wminus = float(r[s > 0].sum()), float(r[s < 0].sum())
    r2 = np.rint(r * 2).astype(int)                 # mid-ranks are multiples of 0.5
    tot = int(r2.sum())
    dist = np.zeros(tot + 1)
    dist[0] = 1.0
    for k in r2:                                    # distribution of 2*W+ under random signs
        new = dist.copy()
        new[k:] += dist[:-k] if k > 0 else dist
        dist = new / 2.0
    obs, mean = int(round(wplus * 2)), tot / 2.0
    idx = np.arange(tot + 1)
    p = float(dist[np.abs(idx - mean) >= abs(obs - mean) - 1e-9].sum())
    return dict(n=n_all, n_zero=n_zero, n_pos=int((s > 0).sum()), n_neg=int((s < 0).sum()),
                Wplus=wplus, Wminus=wminus, p=min(p, 1.0), r_rb=float((wplus - wminus) / (wplus + wminus)))


def effect_sizes(pre, post):
    """Mean change and standardized effect sizes for paired data (Lakens, 2013)."""
    pre, post = np.asarray(pre, float), np.asarray(post, float)
    n, diff = len(pre), post - pre
    s1, s2, sd = pre.std(ddof=1), post.std(ddof=1), diff.std(ddof=1)
    m = diff.mean()
    d_av = m / ((s1 + s2) / 2) if (s1 + s2) > 0 else np.nan          # Lakens (2013), Eq. 10
    d_z = m / sd if sd > 0 else np.nan
    j = 1 - 3 / (4 * (n - 1) - 1)                                      # Hedges' correction
    return dict(n=n, m_pre=pre.mean(), sd_pre=s1, m_post=post.mean(), sd_post=s2, change=m, sd_change=sd,
                d_av=d_av, g_av=d_av * j, d_z=d_z,
                d_submitted=m / np.sqrt((s1 ** 2 + s2 ** 2) / 2) if (s1 + s2) > 0 else np.nan)


def boot_ci_paired(pre, post, fn, b=B, seed=SEED):
    """95% percentile bootstrap interval for fn(pre, post), resampling pairs."""
    pre, post = np.asarray(pre, float), np.asarray(post, float)
    rng = np.random.default_rng(seed)
    n = len(pre)
    out = np.empty(b)
    for i in range(b):
        k = rng.integers(0, n, n)
        out[i] = fn(pre[k], post[k])
    out = out[np.isfinite(out)]
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_ci_mean(x, b=B, seed=SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (b, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def rank_sum_perm(a, b, n_resamples=200000, seed=SEED):
    """Two-sided permutation p-value for the Wilcoxon rank-sum (Mann-Whitney) statistic with mid-ranks.

    Group labels are permuted (Monte Carlo, fixed seed), so ties need no normal approximation.
    Returns (p, mean_a - mean_b).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan
    ranks = stats.rankdata(np.concatenate([a, b]))
    na, n = len(a), len(a) + len(b)
    expected = na * (n + 1) / 2.0
    obs = abs(ranks[:na].sum() - expected)
    rng = np.random.default_rng(seed)
    hits, done, chunk = 0, 0, 20000
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        idx = np.argsort(rng.random((m, n)), axis=1)[:, :na]
        hits += int((np.abs(ranks[idx].sum(axis=1) - expected) >= obs - 1e-9).sum())
        done += m
    return (hits + 1) / (n_resamples + 1), float(a.mean() - b.mean())
