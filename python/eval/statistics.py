"""statistics.py — multiple-testing-aware statistical tests.

- deflated_sharpe       Bailey & Lopez de Prado (2014)
- probabilistic_sharpe  Lopez de Prado (2012)
- diebold_mariano       HLN small-sample-corrected DM with Newey-West variance
- reality_check         Stationary block bootstrap (Politis & Romano)
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy import stats

_EULER = 0.5772156649015329


def probabilistic_sharpe(
    sharpe: float,
    n_observations: int,
    *,
    target: float = 0.0,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """P(true Sharpe > target | observed sharpe). Range [0, 1]."""
    if n_observations < 2:
        return float("nan")
    n = n_observations
    sr = float(sharpe)
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom <= 0:
        return float("nan")
    z = (sr - target) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(stats.norm.cdf(z))


def deflated_sharpe(
    sharpe: float,
    *,
    n_observations: int,
    n_trials: int = 1,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Probability the Sharpe is real after correcting for selection across n_trials strategies."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    target = _expected_max_sharpe(n_trials)
    return probabilistic_sharpe(sharpe, n_observations,
                                target=target, skew=skew, kurt=kurt)


def _expected_max_sharpe(n_trials: int) -> float:
    """Mertens' approximation for E[max_i SR_i] under N i.i.d. zero-mean unit-variance trials."""
    if n_trials <= 1:
        return 0.0
    # E[max] ≈ (1 - γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e))
    a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    b = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float((1.0 - _EULER) * a + _EULER * b)


def diebold_mariano(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    *,
    h: int = 1,
) -> tuple[float, float]:
    """HLN small-sample-corrected DM test. H0: equal forecast accuracy.

    Returns (DM_statistic, two-sided p_value).
    """
    a = np.asarray(losses_a, dtype=np.float64).reshape(-1)
    b = np.asarray(losses_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("loss series must be the same length")
    n = a.size
    if n < 4:
        return float("nan"), float("nan")
    d = a - b
    d_bar = float(d.mean())
    # Newey-West long-run variance with truncation lag h-1
    gamma0 = float(((d - d_bar) ** 2).mean())
    var_d = gamma0
    for k in range(1, h):
        gk = float(((d[k:] - d_bar) * (d[:-k] - d_bar)).mean())
        var_d += 2.0 * (1.0 - k / h) * gk
    if var_d <= 0:
        return float("nan"), float("nan")
    dm = d_bar / math.sqrt(var_d / n)
    # Harvey-Leybourne-Newbold small-sample correction
    correction = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm * correction
    # Two-sided p-value using t with (n-1) df
    p = 2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=n - 1))
    return float(dm_hln), float(p)


def reality_check(
    candidate_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    block_size: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[int, float]:
    """White's Reality Check via stationary block bootstrap. Returns {strategy_idx: p_value}."""
    if rng is None:
        rng = np.random.default_rng(0)
    cand = np.asarray(candidate_returns, dtype=np.float64)
    bench = np.asarray(benchmark_returns, dtype=np.float64).reshape(-1)
    if cand.ndim != 2:
        raise ValueError("candidate_returns must be 2D (n_strategies, n_periods)")
    n_strats, n_periods = cand.shape
    if bench.size != n_periods:
        raise ValueError("benchmark length must equal n_periods")
    if block_size is None:
        block_size = max(2, int(math.sqrt(n_periods)))

    excess = cand - bench[None, :]                     # (S, T)
    obs_stat = excess.mean(axis=1)                     # observed mean-excess per strategy

    p_geom = 1.0 / block_size
    bootstrap_max = np.empty(n_bootstrap)
    centred = excess - obs_stat[:, None]               # centre under H0: zero mean

    for b in range(n_bootstrap):
        idx = _stationary_bootstrap_indices(n_periods, p_geom, rng)
        sample = centred[:, idx]
        means = sample.mean(axis=1)
        # Hansen's modification to White: per-strategy standardisation by per-strategy std
        # (skipped here; classic White's RC uses raw means)
        # We compute per-strategy max-statistic against own bootstrap distribution
        bootstrap_max[b] = means.max()

    # For each strategy: p = fraction of bootstrap_max >= obs_stat[i]
    p_values: dict[int, float] = {}
    for i in range(n_strats):
        p_values[i] = float((bootstrap_max >= obs_stat[i]).mean())
    return p_values


def _stationary_bootstrap_indices(
    n: int, p_geom: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis-Romano stationary bootstrap: geometric block lengths."""
    out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        start = int(rng.integers(0, n))
        block_len = int(rng.geometric(p_geom))
        block_len = max(1, min(block_len, n - i))
        for j in range(block_len):
            out[i + j] = (start + j) % n
        i += block_len
    return out
