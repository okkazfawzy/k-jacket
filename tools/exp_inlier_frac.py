"""Decisive discriminator experiment: absolute-tolerance inlier fraction.

After a robust torus fit, compute the fraction of ALL original (cleaned) points
that lie within t*r of the fitted torus, for several t. Hypothesis: real elbows
have a large fraction on the tube (stubs are a minority), while non-elbows only
put a small fraction on the fitted torus.

Usage::

    python -m tools.exp_inlier_frac --n 8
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
OUT = Path("artifacts/inlier_frac.json")
TS = (0.2, 0.35, 0.5, 0.75, 1.0)

FAMILIES = [
    "Elbow 90", "Elbow non 90",
    "Pipe", "Flange", "Flange WN", "BlindFlange", "OrificeFlange",
    "Valve", "Safety Valve", "Tee", "Tee RED", "Cross", "Olet",
    "Reducer CONC", "Reducer ECC", "Reducer Insert", "Strainer",
]


def fracs(clean: np.ndarray):
    pts = clean
    n, w_thick, in_extent, (e_arc, e_cross) = E._best_bend_plane(pts)
    center = pts.mean(axis=0)
    u = (pts - center) @ e_arc
    v = (pts - center) @ e_cross
    w = (pts - center) @ n
    out = E._robust_torus_fit(u, v, w)
    if out is None:
        return None
    cx, cy, Rc, zc, r, torus_rel, mask = out
    rho = np.hypot(u - cx, v - cy)
    d = np.abs(np.sqrt((rho - Rc) ** 2 + (w - zc) ** 2) - r)
    return {f"f{t}": float((d <= t * r).mean()) for t in TS}, float(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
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
            try:
                pts = normalize_units(load_xyz(files[i]))
                pts = voxel_downsample(pts, 2.0)
                pts = limit_points(pts, 250_000)
                clean, _ = cleanup_cloud(pts, cfg)
                fr = fracs(clean)
            except Exception:  # noqa: BLE001
                fr = None
            if fr is not None:
                rows.append(fr[0])
        med = {k: float(np.median([x[k] for x in rows])) if rows else None for k in [f"f{t}" for t in TS]}
        results[fam] = {"n": len(rows), "median": med, "rows": rows}
        print(f"  {fam:<16} n={len(rows):>2} " +
              " ".join(f"f{t}={med[f'f{t}']:.3f}" for t in TS) +
              f"  ({time.perf_counter() - t0:.0f}s)", flush=True)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"written -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
