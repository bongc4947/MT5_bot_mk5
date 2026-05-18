"""ewc.py — Elastic Weight Consolidation penalty (Kirkpatrick et al. 2017).

Pure-numpy implementation of the EWC quadratic penalty term, suitable for
plugging into any training loop (PyTorch trainer applies it as an extra
loss term).

Fisher information is approximated by squared gradients of the log-likelihood
on the prior task; here we provide the math container — the trainer is
responsible for computing the Fisher and providing it.

Penalty term:
    L_ewc(θ) = (λ/2) Σ_i F_i (θ_i - θ*_i)²
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EWCPenalty:
    """Wraps a snapshot of (θ*, F) and produces the penalty term.

    Designed to be torch-agnostic. In a torch trainer, replace the numpy
    ops with torch ops and add penalty.compute(current_params) to the loss.
    """
    prior_params: dict[str, np.ndarray]    # θ* — flattened per-tensor name
    fisher:       dict[str, np.ndarray]    # F  — same keys; same shapes
    lambda_:      float = 0.5

    def compute(self, current_params: dict[str, np.ndarray]) -> float:
        total = 0.0
        for name, theta_star in self.prior_params.items():
            if name not in current_params or name not in self.fisher:
                continue
            theta = current_params[name]
            f = self.fisher[name]
            if theta.shape != theta_star.shape or theta.shape != f.shape:
                continue
            total += float(np.sum(f * (theta - theta_star) ** 2))
        return 0.5 * self.lambda_ * total

    def importance_summary(self) -> dict[str, float]:
        """Sum of Fisher per layer — useful for diagnostics."""
        return {name: float(f.sum()) for name, f in self.fisher.items()}
