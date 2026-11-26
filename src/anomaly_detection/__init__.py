"""Python translation of MATLAB anomaly detection scripts.

Exposes algorithm entry points and dataset loaders. See individual modules
for details.
"""

from .algorithms import itpca_anomaly, pca_anomaly, rbad_anomaly, sspbad_anomaly, variance_spectra
from .data import SyntheticDataset, load_synthetic
from .results import AnomalyResult

__all__ = [
    "AnomalyResult",
    "SyntheticDataset",
    "load_synthetic",
    "pca_anomaly",
    "itpca_anomaly",
    "rbad_anomaly",
    "sspbad_anomaly",
    "variance_spectra",
]
