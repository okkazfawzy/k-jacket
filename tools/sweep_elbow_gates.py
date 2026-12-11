"""Gate-threshold sweep for the elbow detector on real Pipework.

Loads the same files as the baseline bench, cleans each cloud ONCE, computes a
threshold-independent "fingerprint" (Rc/r, span, torus_rel, w_ratio, coverage),
caches those to ``artifacts/Elbow*_*.npz``, then replays the gate logic under
several threshold combinations so we can pick calibrated gates.

Usage::

    python -m tools.sweep_elbow_gates --n 40            # fit + sweep (slow)
    python -m tools.sweep_elbow_gates --dump             # failure detail (fast)
"""

from __future__ import annotations

import argparse
import math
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
CACHE = Path("artifacts")


def _is_finite(x: float) -> bool:
    return bool(math.isfinite(x)) and x != float("inf")


def confidence_of(fp: dict) -> float:
    ratio_score = 1.0 / (1.0 + math.exp(-2.0 * (fp["Rc_r"] - 1.6)))
    planar_score = 1.0 / (1.0 + math.exp(6.0 * (fp["w_ratio"] - 0.85)))
    torus_score = 1.0 / (1.0 + 8.0 * fp["torus_rel"])
    return min(1.0, 0.30 * ratio_score + 0.30 * torus_score
               + 0.20 * planar_score + 0.20 * fp["coverage"])


def first_fail(fp: dict, g_torus_rel: float, g_ratio_edge: float,
               g_ratio_upper: float, g_planar: float, g_span_min: float,
               g_conf: float):
    """Return the first failing gate name, or None when accepted."""
    if fp["Rc_r"] < g_ratio_edge:
        return "ratio_edge"
    if fp["Rc_r"] > g_ratio_upper:
        return "ratio_upper"
    if fp["band_frac"] < 0.4:
        return "band_fraction"
    if not (g_span_min <= fp["span_deg"] <= E._SPAN_MAX_DEG):
        return "span"
    if fp["w_ratio"] > g_planar:
        return "planar"
    if fp["torus_rel"] > g_torus_rel:
        return "torus_rel"
    if confidence_of(fp) < g_conf:
        return "confidence"
    return None


def evaluate(fp, *a) -> bool:
    return first_fail(fp, *a) is None


def _fingerprint(points: np.ndarray) -> dict | None:
    """All fit quantities independent of the gate thresholds."""
    if len(points) < 200:
        return None
    n, w_thick, in_extent, (e_arc, e_cross) = E._best_bend_plane(points)
    center = points.mean(axis=0)
    u = (points - center) @ e_arc
    v = (points - center) @ e_cross
    w = (points - center) @ n
    robust = E._robust_torus_fit(u, v, w)
    if robust is None:
        return None
    cx, cy, Rc, zc, r, torus_rel, _inliers = robust
    rho = np.hypot(u - cx, v - cy)
    du = u - cx
    dv = v - cy
    ang = np.arctan2(dv, du)
    rad = np.hypot(du, dv)
    band = np.abs(np.sqrt((rho - Rc) ** 2 + (w - zc) ** 2) - r) <= 1.5 * r
    edges = np.linspace(-np.pi, np.pi, E._MEDIAN_BINS + 1)
    idx = np.clip(np.digitize(ang, edges) - 1, 0, E._MEDIAN_BINS - 1)
    theta0, span, coverage = E._covered_arc(ang[band], idx[band], rad[band])
    return dict(
        Rc=float(Rc), r=float(r), Rc_r=float(Rc / r),
        band_frac=float(band.sum() / max(len(points), 1)),
        span_deg=float(math.degrees(abs(span)) % 360.0),
        w_ratio=float(w_thick / max(2.0 * r, 1e-9)),
        torus_rel=float(torus_rel),
        coverage=float(coverage),
    )


def fit_and_cache(n: int, seed: int) -> None:
    cfg = Phase1Config()
    rng = np.random.default_rng(seed)
    roots = [DATA_ROOT / "Elbow 90", DATA_ROOT / "Elbow non 90"]
    t0 = time.perf_counter()
    done = 0
    for fam in roots:
        files = sorted(fam.glob("*.xyz"))
        sel = rng.choice(len(files), size=min(n, len(files)), replace=False)
        for i in sel:
            f = files[i]
            pts = normalize_units(load_xyz(f))
            pts = voxel_downsample(pts, 2.0)
            pts = limit_points(pts, 250_000)
            clean, _ = cleanup_cloud(pts, cfg)
            fp = _fingerprint(clean)
            if fp is not None:
                np.savez_compressed(str(CACHE / (fam.name.replace(" ", "_") + "_" + f.stem + ".npz")), **fp)
                done += 1
    print(f"fitted+cached {done} clouds in {time.perf_counter() - t0:.0f}s", flush=True)


def load_cache() -> list[tuple[str, dict]]:
    out = []
    for npz in sorted(CACHE.glob("Elbow*_*.npz")):
        with np.load(npz) as d:
            out.append((npz.stem, {k: float(d[k]) for k in d.files}))
    return out


def sweep() -> None:
    fps = load_cache()
    n90 = sum(1 for name, _ in fps if name.startswith("Elbow_90_"))
    print(f"cached fingerprints: {len(fps)} ({n90} Elbow 90, {len(fps) - n90} Elbow non 90)")
    torus_opts = [0.10, 0.125, 0.15, 0.18, 0.22, 0.30]
    edge_opts = [1.45, 1.30, 1.20, 1.10]
    planar_opts = [1.25, 1.40, 1.60]
    print(f"{'torus':>6} {'edge':>5} {'plan':>5} | {'E90':>4} {'EN90':>4} {'ALL':>4}")
    best = []
    for tr in torus_opts:
        for edge in edge_opts:
            for plan in planar_opts:
                ok90 = sum(evaluate(fp, tr, edge, E._RATIO_UPPER, plan, E._SPAN_MIN_DEG, E._CONF_MIN)
                           for name, fp in fps if name.startswith("Elbow_90_"))
                ok45 = sum(evaluate(fp, tr, edge, E._RATIO_UPPER, plan, E._SPAN_MIN_DEG, E._CONF_MIN)
                           for name, fp in fps if not name.startswith("Elbow_90_"))
                best.append((ok90 + ok45, tr, edge, plan, ok90, ok45))
    best.sort(reverse=True)
    for all_ok, tr, edge, plan, ok90, ok45 in best[:20]:
        print(f"{tr:>6.3f} {edge:>5.2f} {plan:>5.2f} | {ok90:>4} {ok45:>4} {all_ok:>4}")
    base = (E._TORUS_REL_MAX, E._RATIO_EDGE, E._RATIO_UPPER, E._PLANAR_TOL,
            E._SPAN_MIN_DEG, E._CONF_MIN)
    print("baseline", tuple(round(x, 3) for x in base), "->",
          sum(evaluate(fp, *base) for _, fp in fps))


def dump() -> None:
    """Per-file failing gate under RELAXED thresholds."""
    g = (0.30, 1.10, E._RATIO_UPPER, 1.60, 8.0, E._CONF_MIN)
    print(f"relaxed gates: torus={g[0]} edge={g[1]} planar={g[3]} span_min={g[4]} conf={g[5]}")
    fails = 0
    for name, fp in load_cache():
        gate = first_fail(fp, *g)
        if gate is None:
            continue
        fails += 1
        print(f"  {name:<30} {gate:<12} Rc/r={fp['Rc_r']:.2f} span={fp['span_deg']:.1f} "
              f"torus_rel={fp['torus_rel']:.3f} w_ratio={fp['w_ratio']:.2f} "
              f"cov={fp['coverage']:.2f} conf={confidence_of(fp):.3f}")
    print(f"failures under relaxed gates: {fails}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="samples per family")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dump", action="store_true", help="failure detail from cache (fast)")
    args = ap.parse_args()
    if args.dump:
        dump()
        return 0
    fit_and_cache(args.n, args.seed)
    sweep()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
