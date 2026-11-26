"""Data generation and loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class SyntheticDataset:
    y: np.ndarray
    r: np.ndarray
    x0: np.ndarray
    a0: np.ndarray
    e0: np.ndarray
    anomaly_columns: np.ndarray
    rank: int
    sigma2: float


def generate_synthetic(
    links: int = 120,
    flows: int = 240,
    timesteps: int = 640,
    rank_ratio: float = 0.2,
    anomaly_density: float = 0.001,
    route_prob: float = 0.05,
    noise_variance: float = 0.1,
    random_state: Optional[np.random.Generator] = None,
) -> SyntheticDataset:
    """Replicates the synthetic data creation from SynthDataAno.m."""
    rng = random_state or np.random.default_rng()
    rank = max(1, int(rank_ratio * min(links, timesteps)))
    sig_f = 1.0 / max(flows, 1)
    sig_t = 1.0 / max(timesteps, 1)

    mf = sig_f * rng.standard_normal((flows, rank))
    mt = sig_t * rng.standard_normal((rank, timesteps))
    x0 = mf @ mt

    a0 = np.zeros((flows, timesteps))
    total_entries = flows * timesteps
    num_anom = max(1, int(anomaly_density * total_entries))
    flat_idx = rng.choice(total_entries, size=num_anom, replace=False)
    signs = rng.choice([-1.0, 1.0], size=num_anom)
    np.put(a0, flat_idx, signs)

    r = rng.binomial(1, route_prob, size=(links, flows)).astype(float)
    e0 = np.sqrt(noise_variance) * rng.standard_normal((links, timesteps))

    y = r @ (x0 + a0) + e0
    anomaly_columns = np.unique(np.nonzero(a0)[1])

    return SyntheticDataset(
        y=y,
        r=r,
        x0=x0,
        a0=a0,
        e0=e0,
        anomaly_columns=anomaly_columns,
        rank=rank,
        sigma2=noise_variance,
    )


# Placeholders to allow user-supplied real data; kept simple on purpose.
def load_synthetic(**kwargs) -> SyntheticDataset:
    """Generate and return a synthetic dataset (alias for generate_synthetic)."""
    return generate_synthetic(**kwargs)
