# Information-Theoretical PCA for Anomaly Detection

Based on: M. F. Kaloorazi and R. C. de Lamare, [“Study of Anomaly Detection Based on Randomized Subspace Methods in IP Networks”](https://arxiv.org/abs/1704.05741), arXiv:1704.05741, 2017. PCA, RBAD, and SSPBAD follow this reference; IT-PCA is this project’s entropy-ranked extension.

Synthetic network-traffic anomaly detection with PCA, information-theoretical PCA (IT-PCA), RBAD, and SSPBAD. The synthetic signal model is \(Y = R(X + A) + V\), where \(X\) is low-rank traffic, \(A\) is sparse flow-level anomalies, \(R\) is a routing matrix, and \(V\) is additive noise.

## Install

```bash
python -m pip install -e '.[analysis]'
```

## Run

```bash
python -m anomaly_detection.experiments.experiment
```

## Layout

- `src/anomaly_detection/` — Python implementation and synthetic experiment.
- `notebooks/experiment.ipynb` — walkthrough and figures.
- `reference/matlab/` — original MATLAB reference scripts; no datasets are included.

## Scope

Experiments use synthetic traffic only. IT-PCA is an exploratory entropy-ranked variant; it is not part of the cited paper.
