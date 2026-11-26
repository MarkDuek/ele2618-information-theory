"""Anomaly detection algorithms on matrices shaped (m, n) where m is the number
of observed variables (e.g., links) and n is the number of samples (e.g., time).
Each returns an AnomalyResult with flagged column indices sorted by residual energy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from numpy.linalg import eigh, qr

from .results import AnomalyResult


def _compute_threshold(eigvals: np.ndarray, rank: int, ca: float = 2.81) -> float:
    """Hotelling-style threshold."""
    eps = 1e-12
    eigvals = np.asarray(eigvals)
    tail = eigvals[rank:]
    phi1 = float(np.sum(tail))
    if phi1 < eps:
        return 0.0

    lamb2 = eigvals ** 2
    lamb3 = eigvals ** 3
    phi2 = float(np.sum(lamb2[rank:]))
    phi3 = float(np.sum(lamb3[rank:]))
    if phi2 < eps:
        return 0.0

    h0 = 1.0 - (2.0 * phi1 * phi3) / (3.0 * (phi2 ** 2))
    term1 = ca * np.sqrt(max(0.0, 2.0 * phi2 * h0 * h0)) / phi1
    term2 = phi2 * h0 * (h0 - 1.0) / (phi1 ** 2)
    return float(phi1 * ((term1 + 1.0 + term2) ** (1.0 / h0)))


def _residual_energy(y: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Compute residual energy per column after projection onto basis."""
    projector = basis @ basis.T
    residual = y - projector @ y
    return np.sum(residual * residual, axis=0)


def _sort_anomalies(residual: np.ndarray, threshold: float) -> AnomalyResult:
    """Sort indices whose residual energy exceeds the threshold (descending energy)."""
    indices = np.flatnonzero(residual >= threshold)
    energies = residual[indices]
    order = np.argsort(energies)[::-1]
    sorted_idx = indices[order]
    sorted_energy = energies[order]
    return AnomalyResult(sorted_idx, sorted_energy, threshold)


def _maybe_kde_curve(
    comp: np.ndarray, bin_edges: np.ndarray, hist: np.ndarray, points: int = 200
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return an optional KDE-style density curve; falls back to smoothed histogram."""
    x_min = float(np.min(comp))
    x_max = float(np.max(comp))
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_min == x_max:
        return None, None
    try:
        from scipy.stats import gaussian_kde  # type: ignore

        kde = gaussian_kde(comp)
        grid = np.linspace(x_min, x_max, points)
        return grid, kde(grid)
    except Exception:
        try:
            kernel = np.array([1.0, 2.0, 1.0], dtype=float)
            kernel /= kernel.sum()
            smoothed = np.convolve(hist, kernel, mode="same")
            centers = bin_edges[:-1] + np.diff(bin_edges) / 2.0
            area = np.trapz(smoothed, centers)
            if area > 0:
                smoothed = smoothed / area
            return centers, smoothed
        except Exception:
            return None, None


def _plot_itpca_histogram(
    comp: np.ndarray,
    bin_edges: np.ndarray,
    hist: np.ndarray,
    entropy: float,
    index: int,
    output_dir: Path,
) -> None:
    """Plot and save a histogram (and optional KDE) for an ITPCA projection."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    widths = np.diff(bin_edges)
    ax.bar(
        bin_edges[:-1],
        hist,
        width=widths,
        align="edge",
        alpha=0.65,
        edgecolor="black",
        label="Histogram",
    )
    kde_x, kde_y = _maybe_kde_curve(comp, bin_edges, hist)
    if kde_x is not None and kde_y is not None:
        ax.plot(kde_x, kde_y, color="tab:red", linewidth=2.0, label="KDE")
    ax.set_xlabel("Projected component value")
    ax.set_ylabel("Probability density")
    ax.set_title(f"ITPCA Histogram — Eigenvector {index} — Entropy = {entropy:.4f}")
    handles, labels = ax.get_legend_handles_labels()
    if handles and labels:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / f"hist_component_{index:02d}.png", dpi=150)
    plt.close(fig)


def _plot_itpca_histogram_panel(
    comps: list[np.ndarray],
    bin_edges: list[np.ndarray],
    hists: list[np.ndarray],
    entropies: np.ndarray,
    comp_indices: list[int],
    output_dir: Path,
    suffix: str = "",
) -> None:
    """Save a single figure per run: stacked histograms with entropy summaries on the side."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    if not comps:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(comps)
    height = max(2.6 * n, 6.2)
    fig = plt.figure(figsize=(10.0, height))
    gs = fig.add_gridspec(nrows=n, ncols=2, width_ratios=[2.6, 1.25], hspace=0.45)

    def _ieee_axes(ax: plt.Axes) -> None:
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.6)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.5)
        ax.minorticks_on()
        ax.tick_params(labelsize=9)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("#4a4a4a")

    hist_color = "#dce6f2"
    hist_edge = "#3b4f63"
    kde_color = "#c53b3b"
    for i, (comp, edges, hist) in enumerate(zip(comps, bin_edges, hists)):
        ax = fig.add_subplot(gs[i, 0])
        widths = np.diff(edges)
        ax.bar(
            edges[:-1],
            hist,
            width=widths,
            align="edge",
            alpha=0.9,
            color=hist_color,
            edgecolor=hist_edge,
            linewidth=0.6,
            label="Histogram",
        )
        kde_x, kde_y = _maybe_kde_curve(comp, edges, hist)
        if kde_x is not None and kde_y is not None:
            ax.plot(kde_x, kde_y, color=kde_color, linewidth=1.4, label="KDE")
        ax.set_ylabel("Density")
        title_idx = comp_indices[i] if i < len(comp_indices) else i
        title_entropy = entropies[title_idx] if title_idx < entropies.size else entropies[i]
        ax.set_title(f"Eigenvector {title_idx} — H = {title_entropy:.4f}", fontsize=10, pad=6)
        _ieee_axes(ax)
        if i == n - 1:
            ax.set_xlabel("Projected component value")
        if i == 0:
            handles, labels = ax.get_legend_handles_labels()
            if handles and labels:
                ax.legend(frameon=False, fontsize=9, loc="upper right")

    side_gs = gs[:, 1].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.25)
    indices = np.arange(entropies.size)

    ax_sum = fig.add_subplot(side_gs[0, 0])
    ax_sum.plot(indices, entropies, color="#1f4e79", marker="x", markersize=3, linewidth=1.2, label="Entropy")
    ax_sum.set_title("Entropy summary", fontsize=10, pad=6)
    ax_sum.set_xlabel("Eigenvector index")
    ax_sum.set_ylabel("Estimated entropy")
    _ieee_axes(ax_sum)
    ax_sum.legend(frameon=False, fontsize=8)

    ax_sorted = fig.add_subplot(side_gs[1, 0])
    order = np.argsort(entropies)[::-1]
    ax_sorted.plot(
        np.arange(entropies.size),
        entropies[order],
        color="#1f4e79",
        marker="x",
        markersize=3,
        linewidth=1.2,
        label="Sorted entropy",
    )
    ax_sorted.set_title("Entropy summary (sorted)", fontsize=10, pad=6)
    ax_sorted.set_xlabel("Ranked eigenvector (by entropy)")
    ax_sorted.set_ylabel("Estimated entropy")
    _ieee_axes(ax_sorted)
    ax_sorted.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    suffix = f"_{suffix}" if suffix else ""
    fig.savefig(output_dir / f"hist_panel{suffix}.png", dpi=150)
    plt.close(fig)


def _plot_itpca_entropy_summary(entropies: np.ndarray, output_dir: Path) -> None:
    """Optionally save a bar plot summarizing entropies across eigenvectors."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    indices = np.arange(entropies.size)
    ax.bar(indices, entropies, color="tab:blue", edgecolor="black")
    ax.set_xlabel("Eigenvector index")
    ax.set_ylabel("Estimated entropy")
    ax.set_title("ITPCA Entropy Summary")
    fig.tight_layout()
    fig.savefig(output_dir / "entropy_summary.png", dpi=150)
    plt.close(fig)


def pca_anomaly(
    y: np.ndarray,
    rank: int,
    center: bool = True,
    ca: float = 2.81,
) -> AnomalyResult:
    """Classical PCA-based detector using covariance eigenvectors and Q-statistic."""
    y = np.asarray(y, dtype=float)
    if center:
        y = y - y.mean(axis=1, keepdims=True)
    _, n = y.shape
    cov = (y @ y.T) / max(n - 1, 1)
    evals, evecs = eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    basis = evecs[:, order[:rank]]
    residual = _residual_energy(y, basis)
    threshold = _compute_threshold(evals, rank, ca)
    return _sort_anomalies(residual, threshold)


def variance_spectra(
    y: np.ndarray,
    power: int = 1,
    random_state: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Compute variance spectra for PCA, RBAD, and SSPBAD bases on centered data."""
    rng = random_state or np.random.default_rng()
    y = np.asarray(y, dtype=float)
    yc = y - y.mean(axis=1, keepdims=True)
    cov = (yc @ yc.T) / max(yc.shape[1] - 1, 1)
    evals, evecs = eigh(cov)
    order = np.argsort(evals)[::-1]
    pca_vars = evals[order]

    # RBAD
    phi = rng.standard_normal((yc.shape[1], yc.shape[0]))
    b = yc @ phi
    for _ in range(power):
        b = yc @ (yc.T @ b)
    q_rbad, _ = qr(b, mode="reduced")
    rbad_vars = np.var(q_rbad.T @ yc, axis=1)

    # SSPBAD
    t2 = rng.standard_normal((yc.shape[0], yc.shape[0]))
    t1 = yc.T @ t2
    t2 = yc @ t1
    q_ssp, _ = qr(t2, mode="reduced")
    ssp_vars = np.var(q_ssp.T @ yc, axis=1)

    return {"PCA": pca_vars, "RBAD": rbad_vars, "SSPBAD": ssp_vars}


def itpca_anomaly(
    y: np.ndarray,
    rank: int,
    center: bool = True,
    ca: float = 2.81,
    plot_subdir: Optional[str] = None,
    max_hist_plots: int = 8,
    plot: bool = True,
) -> AnomalyResult:
    """Information-Theoretic PCA: choose directions with maximal projected entropy."""
    y = np.asarray(y, dtype=float)
    if center:
        y = y - y.mean(axis=1, keepdims=True)
    _, n = y.shape
    cov = (y @ y.T) / max(n - 1, 1)
    evals, evecs = eigh(cov)

    # Estimate differential entropy of each component using a histogram plug-in estimator.
    projections = evecs.T @ y  # shape (m, n)
    entropy_scores = []
    output_dir = Path("plots/itpca_histograms")
    if plot_subdir:
        output_dir = output_dir / plot_subdir
    panel_comps: list[np.ndarray] = []
    panel_edges: list[np.ndarray] = []
    panel_hists: list[np.ndarray] = []
    eps = 1e-12

    # First pass: compute entropy and store histogram data for potential plotting.
    entropy_data = []
    for idx, comp in enumerate(projections):
        hist, bin_edges = np.histogram(comp, bins=50, density=True)
        p = hist / (np.sum(hist) + eps)
        entropy = -np.sum(p * np.log(p + eps))
        entropy_scores.append(entropy)
        if plot:
            entropy_data.append((idx, entropy, comp, hist, bin_edges))
    entropy_scores = np.array(entropy_scores)
    if plot:
        # Select components: max entropy, min entropy, and 60th (if present).
        try:
            max_idx = int(np.argmax(entropy_scores))
            min_idx = int(np.argmin(entropy_scores))
        except Exception:
            max_idx = 0
            min_idx = 0
        sixty_idx = 59 if projections.shape[0] > 59 else None

        # Ensure up to three distinct indices; fall back to additional extremes if needed.
        candidate_indices = []
        for idx in [max_idx, min_idx, sixty_idx]:
            if idx is not None and idx not in candidate_indices:
                candidate_indices.append(idx)
        if len(candidate_indices) < 3:
            try:
                order_desc = np.argsort(entropy_scores)[::-1]
                order_asc = np.argsort(entropy_scores)
                for idx in order_desc:
                    if idx not in candidate_indices:
                        candidate_indices.append(int(idx))
                        break
                for idx in order_asc:
                    if idx not in candidate_indices:
                        candidate_indices.append(int(idx))
                        break
            except Exception:
                pass
        candidate_indices = candidate_indices[:3]

        chosen_indices: list[int] = []
        entropy_lookup = {idx: (comp, hist, bins) for idx, _, comp, hist, bins in entropy_data}
        for idx in candidate_indices:
            if idx in entropy_lookup and len(panel_comps) < max_hist_plots:
                comp, hist, bins = entropy_lookup[idx]
                panel_comps.append(comp)
                panel_edges.append(bins)
                panel_hists.append(hist)
                chosen_indices.append(idx)

        _plot_itpca_histogram_panel(panel_comps, panel_edges, panel_hists, entropy_scores, chosen_indices, output_dir, suffix="")

    order = np.argsort(entropy_scores)[::-1]
    evals_sorted = evals[order]
    basis = evecs[:, order[:rank]]
    residual = _residual_energy(y, basis)
    threshold = _compute_threshold(evals_sorted, rank, ca)
    return _sort_anomalies(residual, threshold)


def rbad_anomaly(
    y: np.ndarray,
    rank: int,
    power: int = 1,
    ca: float = 2.81,
    random_state: Optional[np.random.Generator] = None,
) -> AnomalyResult:
    """Randomized Basis Anomaly Detection (RBAD) using power-iterated random projections."""
    rng = random_state or np.random.default_rng()
    y = np.asarray(y, dtype=float)
    m, t = y.shape
    phi = rng.standard_normal((t, m))
    b = y @ phi
    for _ in range(power):
        b = y @ (y.T @ b)
    q, _ = qr(b, mode="reduced")
    basis = q[:, :rank]
    var_vals = np.var(q.T @ y, axis=1)
    residual = _residual_energy(y, basis)
    threshold = _compute_threshold(var_vals, rank, ca)
    return _sort_anomalies(residual, threshold)


def _random_matrices(m: int, rng: np.random.Generator) -> Iterable[np.ndarray]:
    """Yield four random square matrices (Gaussian, Bernoulli, Rademacher, stochastic)."""
    yield rng.standard_normal((m, m))
    yield rng.binomial(1, 0.5, size=(m, m)).astype(float)
    yield rng.choice([-1.0, 1.0], size=(m, m))
    mat = rng.random((m, m))
    mat /= mat.sum(axis=1, keepdims=True) + 1e-12
    yield mat


def sspbad_anomaly(
    y: np.ndarray,
    rank: int,
    power: int = 1,
    ca: float = 2.81,
    random_state: Optional[np.random.Generator] = None,
) -> Tuple[AnomalyResult, Dict[str, AnomalyResult]]:
    """Switched Subspace-Projected Basis Anomaly Detection (SSPBAD)."""
    rng = random_state or np.random.default_rng()
    y = np.asarray(y, dtype=float)
    m, _ = y.shape
    candidates: Dict[str, AnomalyResult] = {}

    for name, t2 in zip(
        ["gaussian", "bernoulli", "rademacher", "stochastic"],
        _random_matrices(m, rng),
    ):
        t = t2
        for _ in range(power):
            t1 = y.T @ t
            t = y @ t1
        q, _ = qr(t, mode="reduced")
        basis = q[:, :rank]
        var_vals = np.var(q.T @ y, axis=1)
        residual = _residual_energy(y, basis)
        threshold = _compute_threshold(var_vals, rank, ca)
        candidates[name] = _sort_anomalies(residual, threshold)

    best = max(candidates.values(), key=lambda r: r.anomaly_indices.size)
    return best, candidates
