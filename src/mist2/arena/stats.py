"""Interval estimates used by every ARENA table."""
from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (95% by default)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (conservative) binomial interval."""
    if n <= 0:
        return float("nan"), float("nan")
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def rule_of_three(n: int) -> float:
    """Approximate 95% upper bound on a rate when 0 of n events were seen."""
    return 3.0 / n if n > 0 else float("nan")


def zero_upper(n: int, alpha: float = 0.05) -> float:
    """Exact one-sided upper bound for 0 of n: 1 - alpha**(1/n)."""
    return 1 - alpha ** (1 / n) if n > 0 else float("nan")


def cluster_bootstrap_rate(successes, groups, n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% interval for a success rate when trials come in correlated groups
    (several crops of one photo, several outputs per person): resample groups."""
    s = np.asarray(successes, float)
    g = np.asarray(groups)
    ug = np.unique(g)
    if len(ug) < 2:
        return float("nan"), float("nan")
    sums = np.array([s[g == u].sum() for u in ug])
    cnts = np.array([(g == u).sum() for u in ug])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ug), (n_boot, len(ug)))
    rates = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975))


def paired_bootstrap(a, b, groups=None, n_boot: int = 4000, seed: int = 0) -> dict:
    """Mean of (b - a) over paired trials with a 95% bootstrap interval.
    With `groups`, whole groups are resampled. NaN pairs are dropped."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (b - a)[ok]
    g = np.asarray(groups)[ok] if groups is not None else np.arange(len(d))
    if len(d) == 0:
        return {"mean": float("nan"), "ci": (float("nan"), float("nan")), "n": 0}
    ug = np.unique(g)
    sums = np.array([d[g == u].sum() for u in ug])
    cnts = np.array([(g == u).sum() for u in ug])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ug), (n_boot, len(ug)))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return {"mean": float(d.mean()), "ci": (float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))),
            "n": int(len(d)), "groups": int(len(ug))}


def rate(k: int, n: int, groups_succ=None, groups=None) -> dict:
    """One table cell: k/n with Wilson, exact and (if grouped) cluster intervals.

    When every trial agrees (0/n or n/n) the bootstrap interval collapses to a
    point, so a one-sided exact bound is given instead. With groups, that bound
    counts groups, not images, because images in a group are not independent."""
    cell = {"k": int(k), "n": int(n), "rate": k / n if n else float("nan"),
            "wilson": wilson(k, n), "exact": clopper_pearson(k, n)}
    m = n
    if groups is not None and groups_succ is not None:
        cell["cluster"] = cluster_bootstrap_rate(groups_succ, groups)
        m = len(set(groups))
        cell["n_groups"] = m
    if n and k == 0:
        cell["upper95_zero"] = zero_upper(m)
    if n and k == n:
        cell["lower95_all"] = 1 - zero_upper(m)
    return cell
