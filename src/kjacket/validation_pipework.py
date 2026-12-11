"""Validation harness: run the K-JACKET geometric classifier on the public
Pipework industrial point-cloud dataset (DHMun / Korea Univ.), which covers
exactly our three part families (valve / flange / sleeve).

This validates the *pure geometric* classifier (`step3_classify.classify_cloud`
with ``hint="unknown"``) against real, raw industrial scans.

Method (matches the analysis doc):
  1. Load raw ``.xyz`` (Nx3, whitespace separated, may carry large plant
     coordinate offsets).
  2. Voxel-downsample to a bounded point budget for speed.
  3. Reuse ``step2_cleanup.cleanup_cloud`` (SOR + ROR).
  4. Reuse ``step3_classify.classify_cloud(hint="unknown")`` — exercise the
     geometric heuristic, NOT the metadata hint.
  5. Map the Pipework category name to a K-JACKET expected family.
  6. Aggregate accuracy / per-class precision & recall / confusion matrix.

Why it stays lightweight: uses only numpy + scipy + the existing kjacket
functions (no torch, no open3d required) so it runs in the global env.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import Phase1Config
from .step2_cleanup import cleanup_cloud
from .step3_classify import classify_cloud

# Pipework category -> K-JACKET expected family
PIPEWORK_TO_FAMILY: dict[str, str] = {
    "Pipe": "sleeve",
    "Valve": "valve",
    "Safety Valve": "valve",
    "Flange": "flange",
    "BlindFlange": "flange",
    "Flange WN": "flange",
    "OrificeFlange": "flange",
}
# order used in the confusion matrix rows/cols
FAMILIES: list[str] = ["sleeve", "flange", "valve", "unknown"]


@dataclass(slots=True)
class ScanVerdict:
    path: str
    family: str
    expected_family: str
    correct: bool
    confidence: float
    tube_likeness: float
    aspect: float
    points_in: int
    points_clean: int
    diameter_mm: float
    length_mm: float


@dataclass(slots=True)
class ValidationSummary:
    n: int
    accuracy: float
    per_class: dict[str, dict[str, Any]]
    confusion: list[list[int]]
    skipped: list[str] = field(default_factory=list)


def load_xyz(path: str | Path) -> np.ndarray:
    """Load whitespace-separated XYZ point cloud -> (N, 3) float64.

    Some Pipework files carry a leading "point count" header line; fall back
    to skipping the first line when a plain parse reports ragged columns.
    """
    p = str(path)
    try:
        arr = np.loadtxt(p, ndmin=2)
    except ValueError:
        arr = np.loadtxt(p, ndmin=2, skiprows=1)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"not an Nx3 XYZ file: {path}")
    return arr[:, :3].astype(np.float64)


def normalize_units(points: np.ndarray, meter_threshold_units: float = 5.0) -> np.ndarray:
    """Center the cloud and normalise real-world units to millimetres.

    The Pipework scans are raw TLS output in **metres** with large plant
    coordinate offsets. Everything downstream (cleanup radii, voxel size,
    diameter/length reports) is expressed in mm, so we:

      1. subtract the centroid (removes the ~1e4 plant offset that otherwise
         breaks voxel gridding),
      2. if the resulting object extent is implausibly small for mm — meaning
         the file is in metres — rescale x1000.

    ``meter_threshold_units``: an industrial fitting smaller than this in the
    largest dimension (units) cannot be a realistic mm-scaled part (a flange
    is never ~0.4 mm across), so it is taken to be metres. Default 5.0.
    """
    c = points - points.mean(axis=0)
    extent = float((c.max(axis=0) - c.min(axis=0)).max())
    if 0.0 < extent < meter_threshold_units:
        c = c * 1000.0
    return c


def voxel_downsample(points: np.ndarray, voxel_mm: float) -> np.ndarray:
    """Uniform grid decimation (fast, numpy-only; no open3d dependency)."""
    if voxel_mm <= 0:
        return points
    vox = np.floor(points / voxel_mm)
    _, idx = np.unique(vox, axis=0, return_index=True)
    return points[idx]


def limit_points(points: np.ndarray, budget: int) -> np.ndarray:
    """Deterministic cap (sorted order) so many large scans stay fast."""
    if len(points) <= budget:
        return points
    step = len(points) // budget
    return points[::step]


def classify_one(points: np.ndarray, config: Phase1Config | None = None):
    """Return ``(result, aligned_points)`` from the geometric classifier,
    explicitly bypassing any metadata hint (we are testing the heuristic)."""
    config = config or Phase1Config()
    cleaned, _res = cleanup_cloud(points, config)
    return classify_cloud(cleaned, hint="unknown", config=config), cleaned


def validate_scan(path: str | Path, config: Phase1Config | None = None,
                  voxel_mm: float = 2.0, budget: int = 250_000) -> ScanVerdict:
    """Classify one Pipework scan and return its verdict."""
    pts = load_xyz(path)
    raw_n = len(pts)
    pts = normalize_units(pts)
    if voxel_mm > 0:
        pts = voxel_downsample(pts, voxel_mm)
    pts = limit_points(pts, budget)
    (result, _aligned), cleaned = classify_one(pts, config)
    family = Path(path).parent.name
    expected = PIPEWORK_TO_FAMILY.get(family, "unknown")
    return ScanVerdict(
        path=str(path),
        family=result.part_family,
        expected_family=expected,
        correct=result.part_family == expected,
        confidence=result.confidence,
        tube_likeness=result.detail.get("tube_likeness", 0.0),
        aspect=result.detail.get("aspect", 0.0),
        points_in=raw_n,
        points_clean=len(cleaned),
        diameter_mm=result.pipe_diameter_mm,
        length_mm=result.pipe_length_mm,
    )


def run_validation(dataset_root: str, families: list[str] | None = None,
                   per_family: int = 20, seed: int = 0,
                   config: Phase1Config | None = None,
                   voxel_mm: float = 2.0, budget: int = 250_000,
                   verbose: bool = True) -> ValidationSummary:
    """Validate a random, reproducible subset of each requested family."""
    rng = np.random.default_rng(seed)
    root = Path(dataset_root)
    targets = {Path(f).name: f for f in (families or list(PIPEWORK_TO_FAMILY))}
    verdicts: list[ScanVerdict] = []
    skipped: list[str] = []

    for dirname, family in targets.items():
        d = root / dirname
        if not d.is_dir():
            skipped.append(dirname)
            continue
        files = sorted(d.glob("*.xyz"))
        if not files:
            skipped.append(dirname)
            continue
        n = min(per_family, len(files))
        chosen = rng.choice(files, size=n, replace=False)
        for f in chosen:
            try:
                v = validate_scan(f, config, voxel_mm=voxel_mm, budget=budget)
                verdicts.append(v)
                if verbose:
                    tag = "OK " if v.correct else "MISS"
                    print(f"[{tag}] {family:<13}->{v.family:<8} "
                          f"conf={v.confidence:.2f} tube={v.tube_likeness:.2f} "
                          f"aspect={v.aspect:.2f} pts={v.points_clean}")
            except Exception as exc:  # noqa: BLE001 - per-file resilience
                skipped.append(f"{dirname}/{f.name}: {exc}")

    return summarize(verdicts, skipped)


def summarize(verdicts: list[ScanVerdict], skipped: list[str]) -> ValidationSummary:
    idx = {f: i for i, f in enumerate(FAMILIES)}
    conf = [[0] * len(FAMILIES) for _ in FAMILIES]
    per_class: dict[str, dict[str, Any]] = {f: {"tp": 0, "fp": 0, "fn": 0, "n": 0}
                                            for f in FAMILIES}
    for v in verdicts:
        conf[idx[v.expected_family]][idx[v.family]] += 1
        per_class[v.expected_family]["n"] += 1
        if v.correct:
            per_class[v.expected_family]["tp"] += 1
        else:
            per_class[v.family]["fp"] += 1
            per_class[v.expected_family]["fn"] += 1

    for fam, d in per_class.items():
        prec = d["tp"] / (d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) else 0.0
        rec = d["tp"] / (d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) else 0.0
        d["precision"] = round(prec, 4)
        d["recall"] = round(rec, 4)
        d["support"] = d["n"]

    n = len(verdicts)
    acc = sum(v.correct for v in verdicts) / n if n else 0.0
    return ValidationSummary(n=n, accuracy=round(acc, 4),
                             per_class=per_class, confusion=conf, skipped=skipped)
