import argparse
import json

import numpy as np
import trimesh


def pick_axis(s3):
    feats = {f["type"]: f for f in s3.get("features", [])}
    if "cylinder" in feats:
        return np.asarray(feats["cylinder"]["axis"], dtype=float)
    axes = np.asarray(s3.get("pca_axes", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]), dtype=float)
    if axes.shape == (3, 3):
        vals = []
        for k in range(3):
            v = axes[k]
            proj = np.abs(np.asarray([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]) @ v)
            vals.append((k, float(max(proj))))
        axes2 = np.delete(axes, max(vals, key=lambda t: t[1])[0], axis=0)
        return axes2[0]
    return axes[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bins", type=int, default=400)
    ap.add_argument("--axis", default=None)
    args = ap.parse_args()

    mesh = trimesh.load(args.mesh, force="mesh")
    mesh.fix_normals()
    v = mesh.vertices.astype(np.float64)

    s3 = json.load(open(args.report, encoding="utf-8"))
    if args.axis:
        a = np.array([float(x) for x in args.axis.split(",")], dtype=float)
    else:
        a = pick_axis(s3)
    ln = np.linalg.norm(a)
    if ln < 1e-9:
        a = np.array([0.0, 1.0, 0.0])
    else:
        a = a / ln

    c = v.mean(0)
    h = (v - c) @ a
    perp = v - c - np.outer(h, a)
    r = np.linalg.norm(perp, axis=1)

    zmin, zmax = float(h.min()), float(h.max())
    dz = (zmax - zmin) / max(1, args.bins)
    if dz <= 0:
        dz = 1.0
    rmax = np.zeros(args.bins)
    idx = np.floor((h - zmin) / dz).astype(int)
    idx = np.clip(idx, 0, args.bins - 1)
    for i in range(args.bins):
        sel = idx == i
        if sel.any():
            rmax[i] = float(r[sel].max())

    tol = max(1e-6, 0.01 * float(r.max())) if r.size else 1e-6
    pts = [[0.0, zmin]]
    cur = 0.0
    for i in range(args.bins):
        zc = zmin + (i + 0.5) * dz
        ri = float(rmax[i])
        if ri < tol:
            continue
        if abs(ri - cur) > tol:
            if abs(cur) > tol:
                pts.append([cur, zc])
            pts.append([ri, zc])
            cur = ri
    if abs(cur) <= tol:
        pts = [[0.0, zmin], [0.0, zmax]]
    else:
        pts.append([cur, zmax])
        pts.append([0.0, zmax])

    rings = [[round(float(x), 5), round(float(y), 5)] for x, y in pts]
    meta = {
        "axis": a.tolist(),
        "origin": [round(float(x), 5) for x in c.tolist()],
        "zmin": round(zmin, 5),
        "zmax": round(zmax, 5),
        "bins": args.bins,
        "tol": round(tol, 6),
        "n_profile_pts": len(rings),
    }
    Path = __import__("pathlib").Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({"rings": rings, **meta}, indent=2), encoding="utf-8"
    )
    print("STEP3B PROFILE OK axis=", a.tolist(), "n=", len(rings))


if __name__ == "__main__":
    main()