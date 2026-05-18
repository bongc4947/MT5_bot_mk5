"""reservoir.py — Algorithm-R reservoir + per-regime quota wrapper.

Used by Phase 4 to maintain a fixed-size sample of historical training data
that survives streaming updates and preserves rare-regime coverage.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class ReservoirSampler(Generic[T]):
    """Vitter's Algorithm R: uniform sample of size `capacity` from a stream."""
    capacity: int
    rng:      random.Random = field(default_factory=lambda: random.Random(0))

    samples:  list = field(default_factory=list)
    seen:     int  = 0

    def add(self, item: T) -> None:
        self.seen += 1
        if len(self.samples) < self.capacity:
            self.samples.append(item)
        else:
            j = self.rng.randint(0, self.seen - 1)
            if j < self.capacity:
                self.samples[j] = item

    def get(self) -> list:
        return list(self.samples)

    def __len__(self) -> int:
        return len(self.samples)


@dataclass
class RegimeBucketReservoir:
    """Per-bucket reservoir with target quotas. Total ≈ sum(quotas)."""
    quotas: dict[str, int]
    rng:    random.Random = field(default_factory=lambda: random.Random(0))

    _buckets: dict[str, ReservoirSampler] = field(default_factory=dict)

    def __post_init__(self):
        for name, cap in self.quotas.items():
            self._buckets[name] = ReservoirSampler(capacity=cap, rng=self.rng)

    def add(self, bucket: str, item) -> None:
        if bucket not in self._buckets:
            # Auto-create with default quota = 100
            self._buckets[bucket] = ReservoirSampler(capacity=100, rng=self.rng)
        self._buckets[bucket].add(item)

    def all_samples(self) -> list:
        out = []
        for sampler in self._buckets.values():
            out.extend(sampler.get())
        return out

    def bucket_sizes(self) -> dict[str, int]:
        return {name: len(s) for name, s in self._buckets.items()}
