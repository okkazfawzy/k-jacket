"""Benchmark the elbow detector against the REAL Pipework dataset
(DHMun / Korea Univ. — ``data/datasets/pipework_full``).

Elbows are the only family we can label by directory name precisely
(``Elbow 90`` / ``Elbow non 90``); here we measure pass-rate and the
dominant rejection reasons so we can tune gates on realistic, cluttered
industrial clouds (attached stubs, flanges, scanning artefacts).

Usage::

    python -m tools.bench_elbow_pipework [--n N] [--out OUT.json]

Requires only numpy/scipy (no torch/open3d) — runs in the global env.
"""

from __future__ import annotations

import argparse
import json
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

# which gates can reject a candidate, in evaluation order
GATE_ORDER = [
    "n_points", "centre_fit", "torus_fit", "ratio_edge", "ratio_upper",
    "band_fraction", "span", "planar", "torus_rel", "confidence",
]


def _is_finite(x: float) -> bool:
    return bool(math.isfinite(x)) and x != float("inf")


def reason_for(points: np.ndarray, config: Phase1Config):
    """Replicate detect_elbow's rejection logic.

    Returns ``(reason, metrics)``: ``reason`` is the gate name (or ``None``
    when accepted); ``metrics`` carries the numeric values that feed each gate
    so we can tune thresholds from real data.
    """
    if len(points) < 200:
        return "n_points", {}
    n, w_thick, in_extent, (e_arc, e_cross) = E._best_bend_plane(points)
    center = points.mean(axis=0)
    u = (points - center) @ e_arc
    v = (points - center) @ e_cross
    w = (points - center) @ n
    if config.elbow_robust_fit:
        robust = E._robust_torus_fit(u, v, w)
        if robust is None:
            return "centre_fit", {}
        cx, cy, Rc, zc, r, torus_rel, _inliers = robust
        fit_residual = (torus_rel * r) ** 2
    else:
        cx, cy, fit_residual = E._fit_arc_centre(u, v, w)
        if not (_is_finite(cx) and _is_finite(cy)):
            return "centre_fit", {}
        Rc, zc, r = E._torus_circle_fit(np.hypot(u - cx, v - cy), w)
    rho = np.hypot(u - cx, v - cy)
    w_ratio = w_thick / max(2.0 * r, 1e-9)
    torus_rel = float(np.sqrt(max(fit_residual, 0.0))) / max(r, 1e-9)
    if Rc < E._RATIO_EDGE * r:
        return "ratio_edge", {"Rc_r": Rc / r}
    if Rc > E._RATIO_UPPER * r:
        return "ratio_upper", {"Rc_r": Rc / r}
    band = np.abs(np.sqrt((rho - Rc) ** 2 + (w - zc) ** 2) - r) <= 1.5 * r
    if band.sum() < 0.4 * len(points):
        return "band_fraction", {"band_frac": float(band.sum() / max(len(points), 1))}
    du = u[band] - cx
    dv = v[band] - cy
    ang = np.arctan2(dv, du)
    rad = np.hypot(du, dv)
    edges = np.linspace(-np.pi, np.pi, E._MEDIAN_BINS + 1)
    idx = np.clip(np.digitize(ang, edges) - 1, 0, E._MEDIAN_BINS - 1)
    theta0, span, coverage = E._covered_arc(ang, idx, rad)
    span_deg = math.degrees(abs(span)) % 360.0
    if not (E._SPAN_MIN_DEG <= span_deg <= E._SPAN_MAX_DEG):
        return "span", {"span_deg": span_deg}
    if w_ratio > E._PLANAR_TOL:
        return "planar", {"w_ratio": w_ratio}
    if torus_rel > E._TORUS_REL_MAX:
        return "torus_rel", {"torus_rel": torus_rel, "Rc_r": Rc / r}
    ratio_score = 1.0 / (1.0 + math.exp(-2.0 * (Rc / r - 1.6)))
    planar_score = 1.0 / (1.0 + math.exp(6.0 * (w_ratio - 0.85)))
    torus_score = 1.0 / (1.0 + 8.0 * torus_rel)
    confidence = min(1.0, 0.30 * ratio_score + 0.30 * torus_score
                     + 0.20 * planar_score + 0.20 * coverage)
    if confidence < E._CONF_MIN:
        return "confidence", {"conf": confidence, "torus_rel": torus_rel,
                              "Rc_r": Rc / r, "coverage": coverage,
                              "w_ratio": w_ratio}
    return None, {"torus_rel": torus_rel, "Rc_r": Rc / r, "w_ratio": w_ratio,
                  "coverage": coverage, "span_deg": span_deg}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="samples per family")
    ap.add_argument("--out", type=str, default="artifacts/bench_elbow.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--robust", action="store_true",
                    help="use the iterative trimmed torus fit (config.elbow_robust_fit)")
    args = ap.parse_args()

    cfg = Phase1Config()
    if args.robust:
        cfg.elbow_robust_fit = True
    rng = np.random.default_rng(args.seed)
    roots = [DATA_ROOT / "Elbow 90", DATA_ROOT / "Elbow non 90"]

    stats = {"per_family": {}, "all": {"n": 0, "ok": 0, "detected": 0}}
    rows = []
    for fam in roots:
        files = sorted(fam.glob("*.xyz"))
        sel = rng.choice(len(files), size=min(args.n, len(files)), replace=False)
        reasons = {}
        n_ok = 0
        for i in sel:
            f = files[i]
            t0 = time.perf_counter()
            try:
                pts = normalize_units(load_xyz(f))
                pts = voxel_downsample(pts, 2.0)
                pts = limit_points(pts, 250_000)
                clean, _ = cleanup_cloud(pts, cfg)
                reason, metrics = reason_for(clean, cfg)
                res = E.detect_elbow(clean, cfg)
            except Exception as exc:  # noqa: BLE001 - resilient per-file
                rows.append({"family": fam.name, "file": f.name, "sec": 0.0,
                             "points": 0, "reason": f"ERROR: {exc}", "detected": False,
                             "metrics": {}})
                reasons["ERROR"] = reasons.get("ERROR", 0) + 1
                continue
            dt = time.perf_counter() - t0
            rows.append({
                "family": fam.name, "file": f.name, "sec": round(dt, 2),
                "points": len(clean), "reason": reason or "ACCEPT",
                "detected": res is not None,
                "metrics": metrics,
                "Rc_mm": float(res.centerline_radius_mm) if res else None,
                "r_mm": float(res.tube_radius_mm) if res else None,
                "span_deg": (res.detail["arc_span_deg"] if res else None),
                "conf": float(res.confidence) if res else None,
            })
            ok = res is not None
            n_ok += ok
            reasons[reason or "ACCEPT"] = reasons.get(reason or "ACCEPT", 0) + 1
        stats["per_family"][fam.name] = {
            "n": min(args.n, len(files)), "detected": n_ok,
            "reasons": reasons, "rate": round(n_ok / max(1, min(args.n, len(files))), 3),
        }
        stats["all"]["n"] += stats["per_family"][fam.name]["n"]
        stats["all"]["detected"] += n_ok

    stats["all"]["rate"] = round(stats["all"]["detected"] / max(1, stats["all"]["n"]), 3)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stats": stats, "rows": rows}, indent=2))

    for fam, s in stats["per_family"].items():
        print(f"{fam:<14} detected {s['detected']}/{s['n']} ({s['rate']:.0%})")
        for k, v in sorted(s["reasons"].items(), key=lambda kv: -kv[1])[:5]:
            print(f"    {k:<12} {v}")
    print(f"ALL  {stats['all']['detected']}/{stats['all']['n']} ({stats['all']['rate']:.0%})")
    print(f"written -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())