"""Pre-cleanup voxel downsampling (edge-preserving, deterministic).

Pure functions; persistence owned by the pipeline orchestrator.

Rationale: raw scans from handheld/tripod scanners easily reach millions of
points. Naive uniform voxel grids flatten features (flange edges, valve
stems). We therefore keep high-curvature points (edges/corners) untouched
and voxel-grid only the smooth, redundant region.

Determinism: the voxel cell representative is the lexicographically-first
point of the cell (stable np.unique ordering), so identical input yields
identical output on any platform.
"""

from __future__ import annotations

from scipy.spatial import cKDTree

from .config import Phase1Config


def voxel_downsample(points, voxel_size_mm: float, curvature_k: int = 16,
                     keep_curvature_quantile: float = 0.90,
                     config: Phase1Config | None = None) -> tuple[object, dict]:
    """Return ``(downsampled, stats)``. No-op if ``voxel_size_mm`` is None/<=0."""
    import numpy as np

    config = config or Phase1Config()
    if voxel_size_mm is None or voxel_size_mm <= 0:
        return points, {"skipped": True, "input_points": int(len(points)), "output_points": int(len(points))}

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 1000:
        return points, {"skipped": True, "input_points": int(len(pts)), "output_points": int(len(pts))}

    curvature = _surface_variation(pts, min(curvature_k, max(3, len(pts) // 20)))
    threshold = float(np.quantile(curvature, keep_curvature_quantile))
    feature_mask = curvature >= threshold

    features = pts[feature_mask]
    smooth = pts[~feature_mask]
    smoothed = _grid_sample(smooth, voxel_size_mm)

    out = np.vstack([features, smoothed]) if len(smoothed) else features
    stats = {
        "skipped": False,
        "input_points": int(len(pts)),
        "output_points": int(len(out)),
        "feature_points": int(len(features)),
        "voxel_size_mm": float(voxel_size_mm),
    }
    return out, stats


def _surface_variation(points, k: int):
    """Normalized roughness 0..1: PCA residual over a local neighborhood."""
    import numpy as np

    n = len(points)
    neighbor_idx = cKDTree(points).query(points, k=min(k, n))[1]
    if neighbor_idx.ndim == 1:
        neighbor_idx = neighbor_idx[:, None]
    nb = points[neighbor_idx]  # (n, k, 3)
    cent = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", cent, cent) / (k or 1)
    eigvals = np.linalg.eigvalsh(cov)  # ascending
    total = eigvals.sum(axis=1) + 1e-12
    return eigvals[:, 0] / total


def _grid_sample(points, voxel_size: float):
    """Coarse voxel sampling: one deterministic point per occupied cell."""
    import numpy as np

    if len(points) == 0:
        return points
    keys = np.floor(points / voxel_size).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[idx]