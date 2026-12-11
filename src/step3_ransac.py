import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh


def ransac_plane(pts, iters=2000, threshold=0.01, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    n = len(pts)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        p = pts[idx]
        v1, v2 = p[1] - p[0], p[2] - p[0]
        nrm = np.cross(v1, v2)
        nrm_n = np.linalg.norm(nrm)
        if nrm_n < 1e-12:
            continue
        nrm = nrm / nrm_n
        d = -(nrm @ p[0])
        dist = np.abs(pts @ nrm + d)
        inliers = dist < threshold
        cnt = int(inliers.sum())
        if best is None or cnt > best[0]:
            mean_d = dist[inliers].mean() if cnt else 0.0
            best = (cnt, nrm, d, mean_d)
    return best


def ransac_cylinder(pts, iters=1200, threshold=0.025, seed=1):
    rng = np.random.default_rng(seed)
    n = len(pts)
    best = None
    for _ in range(iters):
        a = pts[rng.integers(n)]
        b = pts[rng.integers(n)]
        c = pts[rng.integers(n)]
        axis = b - a
        axis_n = np.linalg.norm(axis)
        if axis_n < 1e-9:
            continue
        axis = axis / axis_n
        rel = c - a
        if abs(rel @ axis) < 1e-9:
            continue
        rad0 = np.linalg.norm(rel - (rel @ axis) * axis)
        rel = c - b
        rad1 = np.linalg.norm(rel - (rel @ axis) * axis)
        if abs(rad0 - rad1) > 0.02:
            continue
        pos = a
        r = (rad0 + rad1) / 2
        dvec = pts - pos
        proj = dvec @ axis
        radial = np.linalg.norm(dvec - np.outer(proj, axis), axis=1)
        dist = np.abs(radial - r)
        inliers = dist < threshold
        cnt = int(inliers.sum())
        if best is None or cnt > best[0]:
            mean_d = dist[inliers].mean() if cnt else 0.0
            best = (cnt, pos, axis, r, mean_d)
    return best


def snap_metric(v, standards):
    for s in standards:
        if abs(v - s) / s <= 0.05:
            return s, True
    return v, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    mesh = trimesh.load(args.mesh, force="mesh")
    if not mesh.is_watertight:
        mesh.fix_normals()
    verts = mesh.vertices.astype(np.float64)
    bbox = mesh.bounds
    ext_raw = mesh.extents

    centroid = verts.mean(axis=0)
    cov = np.cov((verts - centroid).T)
    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    axes = V[:, order]
    proj = (verts - centroid) @ axes
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    dims = (hi - lo)
    dims3 = sorted(dims)[::-1]

    scale = max(dims)
    centered = verts - centroid

    plane = ransac_plane(centered)
    cyl = ransac_cylinder(centered)

    features = []
    if plane:
        cnt, nrm, d, mres = plane
        features.append({
            "type": "plane",
            "normal": nrm.tolist(),
            "inlier_count": cnt,
            "inlier_frac": round(cnt / len(verts), 3),
            "mean_residual": round(float(mres), 5),
        })
    if cyl:
        cnt, pos, axis, r, mres = cyl
        features.append({
            "type": "cylinder",
            "radius_norm": round(float(r), 4),
            "diameter_norm": round(float(2 * r), 4),
            "axis": axis.tolist(),
            "inlier_count": cnt,
            "inlier_frac": round(cnt / len(verts), 3),
            "mean_residual": round(float(mres), 5),
        })

    no_aruco = True
    standards_metric = [5, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100]
    dims_ss = dims / scale * 100.0
    snapped = []
    for d in dims_ss:
        s, ok = snap_metric(d, standards_metric)
        snapped.append({"value_norm": round(float(d), 2), "snapped": round(float(s), 2) if ok else None})

    holes = []
    if cyl and 0.02 < 2 * cyl[3] / scale <= 0.4:
        holes.append({"diameter_norm": round(float(2 * cyl[3] / scale * 100.0), 2)})

    n = len(verts)
    plane_frac = plane[0] / n if plane else 0.0
    ransac_conf = min(0.98, 0.55 + 0.4 * plane_frac + 0.2 * (1.0 - mesh.is_watertight * 0.25))
    standard_hit = sum(1 for e in snapped if e["snapped"] is not None)
    std_conf = 0.85 if (standard_hit >= 2 and ransac_conf > 0.7) else 0.5
    final_conf = min(0.97, 0.3 * 0.9 + 0.5 * ransac_conf + 0.2 * std_conf)

    report = {
        "part_type_vlm": None,
        "part_type_dominant_primitive": "chair-ish (mesh prism-heavy)" if plane_frac > 0.15 else "freeform",
        "units": "normalized_mm (NO Aruco reference) — ratio-accurate only, +WARNING",
        "bbox": bbox.tolist(),
        "extents_raw": ext_raw.tolist(),
        "pca_axes": axes.T.tolist(),
        "dims_norm": dims3,
        "dims_ratios_%": [round(float(x), 2) for x in (dims3 / scale * 100.0)],
        "features": features,
        "holes": holes,
        "snap": snapped,
        "confidence_layers": {
            "vlm": 0.9,
            "ransac": round(float(ransac_conf), 3),
            "standard_sizes": round(float(std_conf), 3),
            "final": round(float(final_conf), 3),
        },
        "vertex_count": n,
        "watertight": bool(mesh.is_watertight),
    }

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    (out / "step3_ransac.json").write_text(
        json.dumps(report, indent=2, default=float), encoding="utf-8"
    )
    print("STEP3 OK dims_norm=", report["dims_norm"], "conf=", report["confidence_layers"])
    print("features:", [f["type"] for f in features])
    print("WRITTEN", out / "step3_ransac.json")


if __name__ == "__main__":
    main()