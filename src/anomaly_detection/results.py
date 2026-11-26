from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class AnomalyResult:
    """Container for anomaly detection output."""

    anomaly_indices: np.ndarray  # sorted indices flagged as anomalies
    residual_energy: np.ndarray  # residual energy per sample/column
    threshold: float             # detection threshold used

    def topk(self, k: int) -> "AnomalyResult":
        """Return a copy keeping only the top-k anomalies."""
        k = max(0, min(k, self.anomaly_indices.size))
        idx = self.anomaly_indices[:k]
        res = self.residual_energy[:k]
        return AnomalyResult(idx, res, self.threshold)


def sort_indices_by_energy(indices: Sequence[int], energies: np.ndarray) -> np.ndarray:
    """Sort indices by their corresponding energy values (descending)."""
    energies = np.asarray(energies)
    order = np.argsort(energies)[::-1]
    return np.asarray(indices)[order]
