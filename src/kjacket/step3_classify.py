"""Step 1.3 — Part classification and main-axis inference.

Pure functions; persistence owned by the pipeline orchestrator.

Strategy:

1. Compute the covariance eigen-decomposition of the cleaned cloud.
2. Generate two axis candidates from the PCA (dominant and minor eigenvectors)
   and score each candidate by how well projected points form a tight tube
   (low radial dispersion). Sleeves/elongated bodies resolve to the dominant
   axis; flanges/disks resolve to the minor (thickness) axis.
3. Align the cloud so the winning axis becomes the local Z axis.
4. Classify the part family (sleeve / flange / valve / unknown) with a
   bounding-box + tube-likeness heuristic, emitting an explicit confidence.

Rationale: for a long sleeve the variance along the barrel dominates
(``λ_max``); for a thin flange the variance is spread in the disc plane and
the axis corresponds to ``λ_min``. A single fixed eigenvector cannot serve
both, so we score both candidates.
"""

from __future__ import annotations

import numpy as np

from .config import Phase1Config
from .models import ClassificationResult


def _pca_eigensystem(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (eigenvalues ascending, eigenvectors columns ascending)."""
    center = points.mean(axis=0)
    cov = (points - center).T @ (points - center) / len(points)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)
    return eigvals[order], eigvecs[:, order]


def _rotate_to_z(axis: np.ndarray) -> np.ndarray:
    """Rotation matrix sending unit ``axis`` to (0, 0, 1)."""
    axis = axis / np.linalg.norm(axis)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(axis, z)
    c = float(np.dot(axis, z))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    s = np.linalg.norm(v)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def align_to_z(points: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    return (rotation @ points.T).T


def _radial_dispersion(points: np.ndarray) -> float:
    """Lower = points form a tighter revolve around the local Z axis."""
    radii = np.hypot(points[:, 0], points[:, 1])
    mu = float(np.median(radii))
    if mu <= 0:
        return float("inf")
    return float(np.std(radii) / mu)


def _axis_candidate_score(points: np.ndarray, axis: np.ndarray) -> float:
    rot = _rotate_to_z(axis)
    aligned = align_to_z(points, rot)
    return _radial_dispersion(aligned)


def choose_axis(points: np.ndarray, eigvals: np.ndarray, eigvecs: np.ndarray) -> tuple[np.ndarray, str, float, dict]:
    """Pick the PCA axis candidate with the tightest radial profile.

    Returns ``(axis, axis_source, confidence, detail)``. Confidence reflects
    how clearly the winner beats the loser and the eigen-gap structure.
    """
    cand = {
        "dominant": eigvecs[:, -1] / np.linalg.norm(eigvecs[:, -1]),
        "minor": eigvecs[:, 0] / np.linalg.norm(eigvecs[:, 0]),
    }
    scores = {name: _axis_candidate_score(points, axis) for name, axis in cand.items()}
    best = min(scores, key=scores.get)
    worst_score = max(scores.values())
    best_score = scores[best]
    margin = (worst_score - best_score) / (worst_score + 1e-9)

    eig_gap = float((eigvals[-1] - eigvals[0]) / (eigvals[-1] + 1e-9))
    confidence = float(np.clip(0.5 + 0.5 * margin + 0.3 * eig_gap, 0.0, 1.0))

    return cand[best], best, round(confidence, 4), {
        "candidates": {k: round(v, 6) for k, v in scores.items()},
        "eigen_gap": round(eig_gap, 6),
    }


def _tube_likeness(points: np.ndarray, diam: float, length: float) -> float:
    """Score how much the cloud looks like an open cylinder (0..1)."""
    if diam <= 0:
        return 0.0
    r = diam / 2.0
    radius_std = float(np.std(np.hypot(points[:, 0], points[:, 1])))
    aspect = length / diam
    radial_consistency = 1.0 / (1.0 + radius_std / r)
    elongation = aspect / (1.0 + aspect)  # 0.5 at aspect 1, -> 1 when long
    return float(np.clip(0.6 * radial_consistency + 0.4 * elongation, 0.0, 1.0))


def classify_cloud(
    points: np.ndarray,
    hint: str = "unknown",
    config: Phase1Config | None = None,
) -> tuple[ClassificationResult, np.ndarray]:
    """Return ``(result, points_aligned_to_local_z)``."""
    config = config or Phase1Config()

    if len(points) < 4:
        raise ValueError("too few points for classification")

    eigvals, eigvecs = _pca_eigensystem(points)
    axis, axis_source, axis_conf, detail = choose_axis(points, eigvals, eigvecs)

    rotation = _rotate_to_z(axis)
    pts = align_to_z(points, rotation)

    lo = pts.min(axis=0); hi = pts.max(axis=0)
    # robust extent: trim a 0.5% tail each side so a few residual scan outliers
    # cannot inflate the jacket length (drives STEP/CAD height).
    z_t, z_h = np.percentile(pts[:, 2], [0.5, 99.5])
    length = float(z_h - z_t)
    diam = float(np.median(2.0 * np.hypot(pts[:, 0], pts[:, 1])))
    if diam <= 0:
        diam = float(np.median(hi[:2] - lo[:2]))

    tube = _tube_likeness(pts, diam, length)
    aspect = length / diam if diam > 0 else 0.0

    # Family heuristic (ratio-based, unit-neutral).
    hint = (hint or "unknown").lower()
    if hint in ("sleeve", "pipe", "cylinder", "tube"):
        family, confidence = "sleeve", 0.55 + 0.45 * tube
    elif hint in ("reducer", "conical", "pipe reducer", "cone"):
        family, confidence = "sleeve", 0.5 + 0.5 * tube  # refines to reducer below
    elif hint in ("flange", "tee", "nosepiece"):
        family, confidence = "flange", min(0.9, 0.5 + 0.4 * tube)
    elif hint in ("valve", "gate valve", "ball valve", "jacket"):
        family, confidence = "valve", 0.6
    elif tube > 0.72 and aspect > 2.0:
        family, confidence = "sleeve", 0.7 + 0.3 * tube
    elif aspect < 1.0 and tube > 0.55:
        family, confidence = "flange", 0.6 + 0.35 * tube
    else:
        family, confidence = "valve", 0.5 if aspect < 1.6 else 0.55

    detail.update({"tube_likeness": round(tube, 4), "aspect": round(aspect, 4), "hint": hint})
    result = ClassificationResult(
        part_family=family,
        confidence=round(min(1.0, max(0.0, confidence)), 4),
        axis=[round(float(x), 6) for x in axis],
        axis_source=axis_source,
        pipe_diameter_mm=round(diam, 4),
        pipe_length_mm=round(length, 4),
        method="pca-both",
        detail=detail,
    )
    return result, pts