"""Generate synthetic sleeve-like point-cloud scans for Phase 1 testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


def make_sleeve(n=60_000, radius=57.15, length=300.0, noise=1.2, roughness=0.8,
                rng: np.random.Generator | None = None):
    """Open pipe section (sleeve) plus noise. Diameter ~= 2*radius (mm)."""
    rng = rng or np.random.default_rng(42)
    z = rng.uniform(-length / 2, length / 2, n)          # along local axis
    th = rng.uniform(0, 2 * np.pi, n)
    r = radius + rng.normal(0, roughness, n)              # surface roughness
    x = r * np.cos(th) + rng.normal(0, noise, n)
    y = r * np.sin(th) + rng.normal(0, noise, n)
    pts = np.column_stack([x, y, z])
    outlier_n = int(0.10 * n)                             # 10% scattered outliers
    outliers = rng.uniform([-radius * 4, -radius * 4, -length], 
                           [radius * 4, radius * 4, length], (outlier_n, 3))
    return np.vstack([pts, outliers])


def make_flange(n=60_000, radius=90.0, thickness=35.0, bore_radius=42.0,
                noise=1.0, rng=None):
    rng = rng or np.random.default_rng(7)
    z = rng.uniform(-thickness / 2, thickness / 2, n)
    th = rng.uniform(0, 2 * np.pi, n)
    r = radius + rng.normal(0, 0.6, n)
    # carve the bore hole so it is not a solid disk
    inside_bore = (r < bore_radius)
    n_bore = int(inside_bore.sum())
    r[inside_bore] = rng.uniform(radius * 2.0, radius * 2.2, n_bore)  # push outside
    x = r * np.cos(th) + rng.normal(0, noise, n)
    y = r * np.sin(th) + rng.normal(0, noise, n)
    pts = np.column_stack([x, y, z])
    return pts


def save_ply(points: np.ndarray, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    # trimesh writes PLY point clouds cleanly; no faces -> point cloud.
    cloud = trimesh.Trimesh(vertices=points, process=False)
    cloud.export(str(out), file_type="ply")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="sleeve", choices=["sleeve", "flange"])
    ap.add_argument("--out", default="E:/poc/data/synthetic")
    args = ap.parse_args()

    if args.kind == "sleeve":
        pts = make_sleeve()
        name = "sleeve_test"
        radius_mm = 2.0 * 57.15
    else:
        pts = make_flange()
        name = "flange_test"
        radius_mm = 2.0 * 90.0

    out = Path(args.out) / name
    save_ply(pts, out / "scan.ply")
    (out / "metadata.json").write_text(__import__("json").dumps({
        "job_id": name,
        "client_code": "TEST",
        "equipment_type_hint": "flange" if args.kind == "flange" else "sleeve",
        "calibration_source": "manual_ref",
        "expected_pipe_outer_diameter_mm": radius_mm,
        "camera_model": "synthetic",
        "scan_mode": "scan",
        "notes": f"synthetic {args.kind} test",
    }, indent=2), encoding="utf-8")
    print("wrote", out / "scan.ply", pts.shape)


if __name__ == "__main__":
    main()