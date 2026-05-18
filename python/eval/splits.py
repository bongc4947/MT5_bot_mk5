"""splits.py — Purged k-fold and Combinatorial Purged CV (Lopez de Prado)."""

from __future__ import annotations

from itertools import combinations
from typing import Iterator

import numpy as np


def purged_kfold_splits(
    n_samples: int,
    *,
    n_folds: int = 5,
    label_horizon: int,
    embargo_pct: float = 0.01,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if label_horizon < 0:
        raise ValueError("label_horizon must be >= 0")
    if not 0.0 <= embargo_pct < 1.0:
        raise ValueError("embargo_pct must be in [0, 1)")

    embargo = int(n_samples * embargo_pct)
    edges = np.linspace(0, n_samples, n_folds + 1, dtype=int)
    all_idx = np.arange(n_samples)

    for k in range(n_folds):
        val_lo, val_hi = int(edges[k]), int(edges[k + 1])  # half-open
        if val_hi - val_lo == 0:
            continue
        val_idx = np.arange(val_lo, val_hi)
        # Train = everything outside [val_lo - label_horizon, val_hi + embargo)
        forbid_lo = max(0, val_lo - label_horizon)
        forbid_hi = min(n_samples, val_hi + embargo)
        train_mask = (all_idx < forbid_lo) | (all_idx >= forbid_hi)
        train_idx = all_idx[train_mask]
        if train_idx.size == 0:
            continue
        yield train_idx, val_idx


def combinatorial_purged_splits(
    n_samples: int,
    *,
    n_groups: int = 6,
    n_test_groups: int = 2,
    label_horizon: int,
    embargo_pct: float = 0.01,
) -> Iterator[tuple[np.ndarray, np.ndarray, int]]:
    if n_groups < 2 or n_test_groups < 1 or n_test_groups >= n_groups:
        raise ValueError("require n_groups >= 2 and 1 <= n_test_groups < n_groups")
    if label_horizon < 0:
        raise ValueError("label_horizon must be >= 0")

    boundaries = _group_boundaries(n_samples, n_groups)
    embargo = int(n_samples * embargo_pct)
    all_idx = np.arange(n_samples)

    for path_id, combo in enumerate(combinations(range(n_groups), n_test_groups)):
        val_pieces = []
        forbidden = np.zeros(n_samples, dtype=bool)
        for g in combo:
            lo, hi = boundaries[g]
            val_pieces.append(np.arange(lo, hi))
            forbid_lo = max(0, lo - label_horizon)
            forbid_hi = min(n_samples, hi + embargo)
            forbidden[forbid_lo:forbid_hi] = True
        val_idx = np.concatenate(val_pieces) if val_pieces else np.array([], dtype=int)
        train_idx = all_idx[~forbidden]
        if train_idx.size == 0 or val_idx.size == 0:
            continue
        yield train_idx, val_idx, path_id


def _group_boundaries(n_samples: int, n_groups: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, n_samples, n_groups + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_groups)]
