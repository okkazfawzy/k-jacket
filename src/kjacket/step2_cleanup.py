"""Step 1.2 — Robust statistical cleanup of the point cloud.

Pure functions; all persistence handled by the pipeline orchestrator.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .config import Phase1Config
from .models import CleanupResult


def _neighbor_stats(points: np.ndarray, k: int) -> tuple[float, float]:
    tree = cKDTree(points)
    kk = min(k + 1, len(points))
    dist, _ = tree.query(points, k=kk)
    nn = dist[:, 1:]  # skip self-distance (== 0)
    return float(nn.mean()), float(nn.std())


def stat_outlier(points: np.ndarray, k: int, alpha: float) -> np.ndarray:
    """SOR: keep points whose mean NN distance is within alpha std of the mean."""
    tree = cKDTree(points)
    kk = min(k + 1, len(points))
    dist, _ = tree.query(points, k=kk)
    nn = dist[:, 1:]
    mean_d = nn.mean(axis=1)
    mu, sigma = float(mean_d.mean()), float(mean_d.std())
    if sigma <= 0:  # perfectly regular grid: nothing to remove
        return np.ones(len(points), dtype=bool)
    return mean_d <= mu + alpha * sigma


def radius_outlier(points: np.ndarray, radius: float, min_neighbors: int) -> np.ndarray:
    """ROR: keep points with at least ``min_neighbors`` within ``radius``."""
    tree = cKDTree(points)
    counts = tree.query_ball_point(points, r=radius, return_length=True)
    return counts >= min_neighbors


def cleanup_cloud(points: np.ndarray, config: Phase1Config | None = None, radius_mm: float | None = None):
    """Return ``(cleaned_points, CleanupResult)``."""
    config = config or Phase1Config()

    if len(points) == 0:
        raise ValueError("no points to clean")

    keep_stat = stat_outlier(points, config.k_neighbors, config.sor_alpha)

    if radius_mm is None:
        radius_mm = config.radius_mm
    if radius_mm is None:  # adaptive fallback
        mu, sigma = _neighbor_stats(points, config.k_neighbors)
        radius_mm = mu + sigma

    keep_rad = radius_outlier(points, radius_mm, config.min_radius_neighbors)
    keep = keep_stat & keep_rad
    cleaned = points[keep]

    removed_ratio = 1.0 - len(cleaned) / len(points)
    mu, sigma = _neighbor_stats(cleaned, config.k_neighbors) if len(cleaned) else (0.0, 0.0)

    result = CleanupResult(
        input_points=int(len(points)),
        output_points=int(len(cleaned)),
        removed_ratio=round(float(removed_ratio), 6),
        mean_neighbor_distance_mm=round(mu, 6),
        std_neighbor_distance_mm=round(sigma, 6),
        suggested_radius_mm=round(float(radius_mm), 6),
    )
    return cleaned, result