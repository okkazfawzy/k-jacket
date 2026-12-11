"""Experiment: does iterative trimmed torus fitting separate real elbows from
non-elbows better than the single-shot fit?

For a handful of files per family it prints the plain fit and the robust
(trimmed) fit: r, Rc/r, torus_rel. Elbows should tighten (lower torus_rel,
saner r); non-elbows should stay bad (high torus_rel).

Usage::

    python -m tools.exp_robust_fit
"""

from __future__ import annotations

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

CASES = [
    ("Elbow 90", ["Elbow 90_93_1", "Elbow 90_96_3", "Elbow 90_6_2", "Elbow 90_348_1"]),
    ("Elbow non 90", ["Elbow non 90_10_1", "Elbow non 90_12_1", "Elbow non 90_45_2"]),
    ("Pipe", ["Pipe_1_1", "Pipe_2_1"]),
    ("Flange WN", ["Flange WN_1_1", "Flange WN_2_1"]),
    ("Valve", ["Valve_1_1", "Valve_2_1"]),
    ("Reducer CONC", ["Reducer CONC_1_1", "Reducer CONC_3_1"]),
    ("Strainer", ["Strainer_1_1"]),
    ("Tee", ["Tee_1_1", "Tee_2_1"]),
]


def variant_files(name: str, stems: list[str]) -> list[Path]:
    root = DATA_ROOT / name
    out = []
    for s in stems:
        p = root / (s + ".xyz")
        if p.exists():
            out.append(p)
    if not out:
        out = sorted(root.glob("*.xyz"))[:2]
    return out


def fit_plain(clean: np.ndarray):
    pts = clean
    n, w_thick, in_extent, (e_arc, e_cross) = E._best_bend_plane(pts)
    center = pts.mean(axis=0)
    u = (pts - center) @ e_arc
    v = (pts - center) @ e_cross
    w = (pts - center) @ n
    cx, cy, res = E._fit_arc_centre(u, v, w)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return None
    rho = np.hypot(u - cx, v - cy)
    Rc, zc, r = E._torus_circle_fit(rho, w)
    if Rc <= 0 or r <= 0:
        return None
    tr = float(np.sqrt(max(res, 0.0)) / max(r, 1e-9))
    return dict(r=r, Rc=Rc, ratio=Rc / r, torus_rel=tr, n=len(pts),
                w_ratio=w_thick / (2 * r))


def fit_robust(clean: np.ndarray):
    pts = clean
    n, w_thick, in_extent, (e_arc, e_cross) = E._best_bend_plane(pts)
    center = pts.mean(axis=0)
    u = (pts - center) @ e_arc
    v = (pts - center) @ e_cross
    w = (pts - center) @ n
    out = E._robust_torus_fit(u, v, w)
    if out is None:
        return None
    cx, cy, Rc, zc, r, tr, mask = out
    return dict(r=r, Rc=Rc, ratio=Rc / r, torus_rel=tr, n=int(mask.sum()),
                w_ratio=w_thick / (2 * r))


def main() -> int:
    cfg = Phase1Config()
    for fam, stems in CASES:
        print(f"\n== {fam} ==")
        for f in variant_files(fam, stems):
            try:
                pts = normalize_units(load_xyz(f))
                pts = voxel_downsample(pts, 2.0)
                pts = limit_points(pts, 250_000)
                clean, _ = cleanup_cloud(pts, cfg)
            except Exception as exc:  # noqa: BLE001
                print(f"  {f.name:<26} ERROR {exc}")
                continue
            t0 = time.perf_counter()
            pl = fit_plain(clean)
            t1 = time.perf_counter()
            rb = fit_robust(clean)
            t2 = time.perf_counter()
            def fmt(x):
                if x is None:
                    return "  (fit fail)"
                return (f"r={x['r']:7.1f} Rc={x['Rc']:8.1f} Rc/r={x['ratio']:5.2f} "
                        f"torus_rel={x['torus_rel']:.3f} w_ratio={x['w_ratio']:.2f} n={x['n']}")
            print(f"  {f.name:<26} plain : {fmt(pl)}")
            print(f"  {'':<26} robust: {fmt(rb)}   ({t1 - t0:.1f}s/{t2 - t1:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
