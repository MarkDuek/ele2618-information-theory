"""Synthetic anomaly detection experiments (randomized subspace methods)."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from anomaly_detection.algorithms import itpca_anomaly, pca_anomaly, rbad_anomaly, sspbad_anomaly
from anomaly_detection.data import generate_synthetic


def detection_rate(found: np.ndarray, truth: np.ndarray, top_k: int | None = None) -> float:
    """Fraction of true anomalies recovered."""
    if top_k is not None:
        found = found[:top_k]
    if truth.size == 0:
        return 0.0
    return np.intersect1d(found, truth).size / truth.size


def run_experiment(
    ranks: Iterable[int] = range(2, 15),
    sigma2: float = 0.1,
    random_seed: int = 0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Generate synthetic data and sweep ranks."""
    rng = np.random.default_rng(random_seed)
    ranks_list = list(ranks)
    if not ranks_list:
        return {}
    data = generate_synthetic(
        links=120,
        flows=240,
        timesteps=640,
        rank_ratio=0.2,  # r = 0.2 * m
        anomaly_density=0.001,
        route_prob=0.05,
        noise_variance=sigma2,
        random_state=rng,
    )
    truth = data.anomaly_columns
    results: Dict[str, Tuple[list[int], list[float]]] = {
        "PCA": ([], []),
        "IT-PCA": ([], []),
        "RBAD": ([], []),
        "SSPBAD": ([], []),
    }
    topk = truth.size

    iterator = tqdm(ranks_list, desc="r sweep") if tqdm else ranks_list
    plot_tag = f"sigma_{sigma2:.3f}".replace(".", "p")
    first_rank = ranks_list[0]
    for r in iterator:
        pca_res = pca_anomaly(data.y, rank=r)
        itpca_res = itpca_anomaly(
            data.y,
            rank=r,
            plot_subdir=plot_tag,
            max_hist_plots=4,
            plot=(r == first_rank),
        )
        rbad_res = rbad_anomaly(data.y, rank=r, random_state=rng)
        ssp_res, _ = sspbad_anomaly(data.y, rank=r, random_state=rng)

        results["PCA"][0].append(r)
        results["PCA"][1].append(detection_rate(pca_res.anomaly_indices, truth, topk))

        results["IT-PCA"][0].append(r)
        results["IT-PCA"][1].append(detection_rate(itpca_res.anomaly_indices, truth, topk))

        results["RBAD"][0].append(r)
        results["RBAD"][1].append(detection_rate(rbad_res.anomaly_indices, truth, topk))

        results["SSPBAD"][0].append(r)
        results["SSPBAD"][1].append(detection_rate(ssp_res.anomaly_indices, truth, topk))

    for name, (rs, pds) in results.items():
        results[name] = (np.array(rs), np.array(pds))
    return results


def main() -> None:
    ranks = range(2, 121)
    results_01 = run_experiment(ranks=ranks)
    results_005 = run_experiment(ranks=ranks, sigma2=0.05)
    print("Detection rate per rank (columns are rank, detection_rate) for sigma^2=0.1:")
    for name, (ranks, pds) in results_01.items():
        print(f"\n{name}:")
        for r, pd in zip(ranks, pds):
            print(f"  {r:2d} -> {pd:.3f}")
    print("\nDetection rate per rank for sigma^2=0.05:")
    for name, (ranks, pds) in results_005.items():
        print(f"\n{name}:")
        for r, pd in zip(ranks, pds):
            print(f"  {r:2d} -> {pd:.3f}")
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True, sharey=True)
    style = {
        "PCA": {"color": "b", "marker": "x"},
        "RBAD": {"color": "m", "marker": "*"},
        "SSPBAD": {"color": "k", "marker": "+"},
        "IT-PCA": {"color": "0.5", "marker": "v"},
    }
    # sigma^2 = 0.05 on top
    for name in ["PCA", "RBAD", "SSPBAD", "IT-PCA"]:
        rs, pds = results_005[name]
        axes[0].plot(rs, pds, linestyle="-", **style[name], label=name)
    axes[0].set_title(r"$\sigma^2(V) = 0.05$")
    axes[0].set_ylabel("Detection rate")
    axes[0].grid(True, linestyle=":", linewidth=0.8)
    axes[0].legend(frameon=True, loc="upper right")
    # sigma^2 = 0.1 on bottom
    for name in ["PCA", "RBAD", "SSPBAD", "IT-PCA"]:
        rs, pds = results_01[name]
        axes[1].plot(rs, pds, linestyle="-", **style[name])
    axes[1].set_title(r"$\sigma^2(V) = 0.1$")
    axes[1].set_xlabel("Number of basis $r$")
    axes[1].set_ylabel("Detection rate")
    axes[1].grid(True, linestyle=":", linewidth=0.8)
    # Fix axis limits to the full rank sweep and remove padding
    for ax in axes:
        ax.set_xlim(0, 120)
        ax.set_xmargin(0.0)
        ax.set_ymargin(0.0)
    fig.tight_layout()
    backend = plt.get_backend().lower()
    if backend.endswith("agg"):
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
