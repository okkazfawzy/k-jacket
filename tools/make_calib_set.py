"""T2.1 — Build a synthetic calibration set with exactly-known dimensions.

Generates 3 ODs x {straight sleeve, elbow, flange} = 9 reference cases into
``data/synth_calib/<case>/`` with a per-case ``metadata.json`` that carries the
ground-truth dimensions. This set is the fixed input for the <=1mm accuracy
gates (T2.2 jacket RMS deviation, T2.3 gap report).

Reuse the exact same cloud generators as the unit tests so results are
reproducible and the numbers match what the test-suite asserts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402


def _make_annulus_flange(n=60_000, radius=90.0, thickness=35.0, bore_radius=42.0,
                         seed=7):
    """Realistic flange face scan: an annular disc (points only between the
    bore and the outer rim, plus surface noise) — matches industrial scans
    where the flange is a ring, not a filled disc."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(bore_radius, radius, n)
    th = rng.uniform(0, 2 * np.pi, n)
    x = r * np.cos(th) + rng.normal(0, 1.0, n)
    y = r * np.sin(th) + rng.normal(0, 1.0, n)
    z = rng.uniform(-thickness / 2, thickness / 2, n)
    return np.column_stack([x, y, z])

ROOT = Path(__file__).resolve().parent.parent / "data" / "synth_calib"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from test_phase1 import _make_sleeve, _make_elbow  # noqa: E402

# (case_id, family, OD_mm, params for generator)
CASES = [
    ("straight_114",     "sleeve", 114.3, {"radius": 57.15, "length": 300.0}),
    ("straight_168",     "sleeve", 168.3, {"radius": 84.15, "length": 400.0}),
    ("straight_323",     "sleeve", 323.9, {"radius": 161.95, "length": 500.0}),
    ("elbow90_114",      "elbow",  114.3, {"Ra": 400.0, "R": 57.15, "span_deg": 90.0}),
    ("elbow90_168",      "elbow",  168.3, {"Ra": 600.0, "R": 84.15, "span_deg": 90.0}),
    ("elbow45_114",      "elbow",  114.3, {"Ra": 400.0, "R": 57.15, "span_deg": 45.0}),
    ("flange_180",       "flange", 180.0, {"radius": 90.0, "thickness": 35.0, "bore_radius": 42.0}),
    ("flange_155",       "flange", 155.0, {"radius": 77.5, "thickness": 30.0, "bore_radius": 38.0}),
    ("flange_220",       "flange", 220.0, {"radius": 110.0, "thickness": 40.0, "bore_radius": 52.0}),
]


def _generate(gen, params: dict) -> np.ndarray:
    if gen is _make_sleeve:
        return _make_sleeve(**params)
    if gen is _make_elbow:
        return _make_elbow(**params)
    return _make_annulus_flange(**params)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for case_id, family, od, params in CASES:
        case_dir = ROOT / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        gen = _make_elbow if family == "elbow" else (_make_annulus_flange if family == "flange" else _make_sleeve)
        pts = _generate(gen, params)
        scan = case_dir / "scan.ply"
        trimesh.Trimesh(vertices=pts, process=False).export(str(scan))
        metadata = {
            "case_id": case_id,
            "family": family,
            "reference_od_mm": od,
            "points": int(len(pts)),
            "params": params,
            "expected": {
                "pipe_diameter_mm": od,
            },
        }
        if family == "elbow":
            metadata["expected"]["bend_radius_mm"] = params["Ra"]
            metadata["expected"]["arc_span_deg"] = params["span_deg"]
        (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"{case_id:16s} {family:7s} OD={od:6.1f} pts={len(pts)} -> {scan}")

    (ROOT / "INDEX.md").write_text(
        "# Synthetic calibration set (T2.1)\n\n"
        "Nine fixed-geometry reference cases. Each `scan.ply` is a synthetic cloud "
        "with exactly-known OD (and bend radius / span for elbows). Ground truth in "
        "each `metadata.json`. Input for T2.2 RMS <=1mm gate.\n",
        encoding="utf-8",
    )
    print(f"\nDone. {len(CASES)} cases -> {ROOT}")


if __name__ == "__main__":
    main()