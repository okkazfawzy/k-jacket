"""Experiment: physical bend angle from cross-section centroids.

Measures, per family, the turning angle of the tube centerline (centroid of
on-tube points binned along the arc). Real elbows should turn by their bend
angle; straight pipes / reducers / flanges by ~0.

Usage::

    python -m tools.exp_bend_angle --n 8 --mode robust
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from kjacket.step2_cleanup import cleanup_cloud
from kjacket.config import Phase1Config
from kjacket.validation_pipework import load_xyz, normalize_units, voxel_downsample, limit_points
import kjacket.step3b_elbow as E

DATA_ROOT = Path("data/datasets/pipework_full")
OUT = Path("artifacts/bend_angle.json")

FAMILIES = [
    "Elbow 90", "Elbow non 90",
    "Pipe", "Flange", "Flange WN", "BlindFlange", "OrificeFlange",
    "Valve", "Safety Valve", "Tee", "Tee RED", "Cross", "Olet",
    "Reducer CONC", "Reducer ECC", "Reducer Insert", "Strainer",
]


def measure(clean: np.ndarray, mode: str):
    pts = clean
    n, w_thick, in_extent, (e_arc, e_cross) = E._best_bend_plane(pts)
    center = pts.mean(axis=0)
    u = (pts - center) @ e_arc
    v = (pts - center) @ e_cross
    w = (pts - center) @ n
    if mode == "robust":
        out = E._robust_torus_fit(u, v, w)
        if out is None:
            return None
        cx, cy, Rc, zc, r, torus_rel, _ = out
    else:
        cx, cy, res = E._fit_arc_centre(u, v, w)
        if not (np.isfinite(cx) and np.isfinite(cy)):
            return None
        Rc, zc, r = E._torus_circle_fit(np.hypot(u - cx, v - cy), w)
    if Rc <= 0 or r <= 0:
        return None
    rho = np.hypot(u - cx, v - cy)
    band = np.abs(np.sqrt((rho - Rc) ** 2 + (w - zc) ** 2) - r) <= 1.5 * r
    if band.sum() < 200:
        return None
    ang = np.arctan2(v[band] - cy, u[band] - cx)
    rad = np.hypot(u[band] - cx, v[band] - cy)
    edges = np.linspace(-np.pi, np.pi, E._MEDIAN_BINS + 1)
    idx = np.clip(np.digitize(ang, edges) - 1, 0, E._MEDIAN_BINS - 1)
    theta0, span, coverage = E._covered_arc(ang, idx, rad)
    bend, cons, nb = E._measured_bend_angle(
        u[band] - cx, v[band] - cy, w[band] - zc, theta0, span)
    return dict(bend=bend, cons=cons, nb=nb, Rc_r=float(Rc / r),
                torus_rel=float(torus_rel) if mode == "robust" else None,
                span_deg=float(np.degrees(span) % 360.0), coverage=float(coverage))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mode", choices=["plain", "robust"], default="robust")
    args = ap.parse_args()
    cfg = Phase1Config()
    rng = np.random.default_rng(args.seed)
    results: dict[str, dict] = {}
    for fam in FAMILIES:
        files = sorted((DATA_ROOT / fam).glob("*.xyz"))
        sel = rng.choice(len(files), size=min(args.n, len(files)), replace=False)
        rows = []
        t0 = time.perf_counter()
        for i in sel:
            fname = files[i].stem
            try:
                pts = normalize_units(load_xyz(files[i]))
                pts = voxel_downsample(pts, 2.0)
                pts = limit_points(pts, 250_000)
                clean, _ = cleanup_cloud(pts, cfg)
                m = measure(clean, args.mode)
            except Exception:  # noqa: BLE001
                m = None
            if m is not None:
                m["file"] = fname
                rows.append(m)
        if rows:
            bend = np.array([x["bend"] for x in rows])
            cons = np.array([x["cons"] for x in rows])
            med = dict(bend=float(np.median(bend)), p25=float(np.percentile(bend, 25)),
                       cons=float(np.median(cons)), n=len(rows))
        else:
            med = dict(bend=None, p25=None, cons=None, n=0)
        results[fam] = {"median": med, "rows": rows}
        print(f"  {fam:<16} n={med['n']:>2} bend_med={med['bend']!s:>7} "
              f"bend_p25={med['p25']!s:>7} cons_med={med['cons']!s:>6} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"written -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
