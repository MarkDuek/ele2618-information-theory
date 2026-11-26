# Information-Theoretical PCA for Anomaly Detection

> **Reference:** M. F. Kaloorazi and R. C. de Lamare, [“Study of Anomaly Detection Based on Randomized Subspace Methods in IP Networks”](https://arxiv.org/abs/1704.05741), arXiv:1704.05741, 2017. PCA, RBAD, and SSPBAD follow this reference; IT-PCA is this project's entropy-ranked extension.

This ELE2618 Information Theory final project evaluates subspace-based anomaly detection on synthetic network traffic. It compares classical PCA, randomized basis anomaly detection (RBAD), switched subspace-projected basis anomaly detection (SSPBAD), and an information-theoretical PCA (IT-PCA) variant that ranks PCA directions by projected entropy.

## Model and methods

The synthetic observation model is

\[
Y = R(X + A) + V,
\]

where \(X\) is low-rank traffic, \(A\) contains sparse flow-level anomalies, \(R\) is a Bernoulli routing matrix, and \(V\) is additive Gaussian noise. Each method scores a time column by its squared prediction error (SPE/Q-statistic).

| Method | Basis selection |
| --- | --- |
| PCA | Leading covariance eigenvectors |
| IT-PCA | Covariance eigenvectors ranked by histogram-estimated projection entropy |
| RBAD | Power-iterated Gaussian random projection with QR orthogonalization |
| SSPBAD | Switched Gaussian, Bernoulli, Rademacher, and stochastic random projections |

## Reproduce

```bash
git clone https://github.com/MarkDuek/ele2618-information-theory.git
cd ele2618-information-theory
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis]'
python -m anomaly_detection.experiments.experiment
```

The experiment sweeps the retained rank under \(\sigma^2=0.05\) and \(0.1\), prints detection rates, displays the rank-sweep plot in an interactive Matplotlib backend, and writes IT-PCA histogram panels to `plots/itpca_histograms/`.

For the full walkthrough and figures:

```bash
python -m pip install jupyter
jupyter notebook notebooks/experiment.ipynb
```

## Results snapshot

The following is the saved notebook result for the default synthetic dataset (`seed=0`, 120 links, 240 flows, 640 time steps, rank 10, \(\sigma^2=0.1\)). Detection rate is the fraction of anomalous time columns recovered among the highest-scoring flagged columns.

| Method | Detected columns | Detection rate |
| --- | ---: | ---: |
| PCA | 27 | 0.205 |
| IT-PCA | 44 | 0.333 |
| RBAD | 49 | 0.371 |
| SSPBAD | 50 | 0.379 |

These are a single seeded synthetic run, not a statistical performance claim.

### Residual-energy scores

![Residual-energy scores and Q-statistic thresholds](docs/images/residual-energy.png)

### Rank sweep

![Detection rate across retained ranks and noise levels](docs/images/rank-sweep.png)

### IT-PCA projection histograms

![IT-PCA entropy histograms at sigma squared 0.1](docs/images/itpca-histograms.png)

## Repository layout

- `src/anomaly_detection/` — detector implementations, synthetic data generator, and experiment CLI.
- `notebooks/experiment.ipynb` — interactive walkthrough that generated the committed figures.
- `docs/images/` — exported notebook figures used above.
- `reference/matlab/` — original MATLAB reference scripts; datasets are intentionally excluded.

## Scope and limitations

This repository evaluates synthetic traffic only. IT-PCA is exploratory and is not part of the cited paper. The bundled MATLAB scripts are retained for reference; the Python implementation is the runnable project code.
