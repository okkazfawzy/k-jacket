"""Step 1.4 — Canonical radial profile extraction.

Pure functions; persistence owned by the pipeline orchestrator.

The cloud (already aligned to its local Z axis) is cut into horizontal slices
of ``slice_spacing_mm``; each slice is reduced to a robust radial statistic
that is the canonical diameter at that Z level.

Estimators are family-aware so scan noise does NOT inflate the recovered OD
(convex-hull radii carry a +1..4mm noise bristle bias):

  * hollow shells (sleeve / pipe / elbow / reducer …): the median of the slice's
    point radii after clipping the [5%, 95%] radial band — unbiased for a
    noisy shell.
  * discs (flange / valve): the outer rim is the jacket reference, so we
    circle-fit the outer radial band ([97%, 100%]) — an LS circle fit has no
    noise-vertex inflation and recovers the true rim radius.

``canonical_profile.json`` (written by the orchestrator) is the contract
consumed by CAD generation phases: a list of (z_mm, diameter_mm) pairs.
"""

from __future__ import annotations

import numpy as np

from .config import Phase1Config
from .models import ProfileResult

_DISC_FAMILIES = ("flange", "valve")


def _rim_circle_radius(slab: np.ndarray) -> float:
    """Outer-rim radius for discs (flange/valve) from the axis-aligned slice.

    The adjacent shell points cover an annulus face, so their radial CDF is
    area-weighted (density ~ r). The outer rim band [98%, 100%] is filled by
    points hugging the true rim; the median of that band (measured from the
    axis, not an LS-refitted center) recovers the rim radius without the
    inward shrink of a free circle fit or the bristle bias of the hull max.
    """
    r = np.linalg.norm(slab, axis=1)
    if r.size < 16:
        return float(r.max()) if r.size else 0.0
    band = r[r >= np.quantile(r, 0.98)]
    return float(np.median(band)) if band.size else float(np.median(r))


def _shell_radius(slab: np.ndarray) -> float:
    r = np.linalg.norm(slab, axis=1)
    if r.size < 8:
        return float(np.median(r)) if r.size else 0.0
    lo, hi = np.quantile(r, [0.05, 0.95])
    keep = r[(r >= lo) & (r <= hi)]
    return float(np.median(keep)) if keep.size else float(np.median(r))


def _slice_diameters(
    pts: np.ndarray,
    spacing: float,
    min_points: int,
    family: str = "",
) -> tuple[list[float], list[float]]:
    """Return ``(z_levels_mm, diameters_mm)`` for each valid slice."""
    disc = family in _DISC_FAMILIES
    zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
    n = int(np.ceil((zmax - zmin) / max(spacing, 1e-6))) or 1
    levels = np.linspace(zmin + 1e-9, zmax - 1e-9, n + 1)

    z_levels: list[float] = []
    diameters: list[float] = []
    for a, b in zip(levels[:-1], levels[1:]):
        slab = pts[(pts[:, 2] >= a) & (pts[:, 2] < b), :2]
        if len(slab) < min_points:
            continue
        center = np.median(slab, axis=0)
        if not np.all(np.isfinite(center)):
            continue
        rel = slab - center
        radius = _rim_circle_radius(rel) if disc else _shell_radius(rel)
        if not np.isfinite(radius) or radius <= 0:
            continue
        z_levels.append(round(float((a + b) / 2.0), 4))
        diameters.append(round(2.0 * radius, 4))

    return z_levels, diameters


def _revolved_volume(z_levels: list[float], diameters: list[float]) -> float | None:
    """Volume of revolution of the profile via stacked truncated cones."""
    if len(z_levels) < 2:
        return None
    vol = 0.0
    for i in range(len(z_levels) - 1):
        h = abs(z_levels[i + 1] - z_levels[i])
        r1, r2 = diameters[i] / 2.0, diameters[i + 1] / 2.0
        vol += (np.pi * h / 3.0) * (r1 * r1 + r1 * r2 + r2 * r2)
    return float(vol)


def build_profile(
    pts: np.ndarray,
    config: Phase1Config | None = None,
    family: str = "",
) -> ProfileResult:
    config = config or Phase1Config()

    if len(pts) == 0:
        raise ValueError("cannot profile an empty cloud")

    z_levels, diameters = _slice_diameters(pts, config.slice_spacing_mm,
                                           config.min_points_per_slice, family)
    lo = pts.min(axis=0); hi = pts.max(axis=0)
    bbox = [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]

    volume = _revolved_volume(z_levels, diameters)
    if volume is None:
        volume = float(np.prod(hi - lo))

    return ProfileResult(
        z_min_mm=round(float(lo[2]), 4),
        z_max_mm=round(float(hi[2]), 4),
        slice_spacing_mm=float(config.slice_spacing_mm),
        n_slices=len(diameters),
        diameters=diameters,
        z_levels=z_levels,
        bbox=bbox,
        volume_mm3=round(volume, 4),
    )