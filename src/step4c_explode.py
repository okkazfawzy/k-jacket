import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import trimesh

from mesh_render import autosquare, shaded


def union_find(adj_a, adj_b, n):
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(adj_a.tolist(), adj_b.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    return np.array([find(i) for i in range(n)])


def segment_regions(mesh, angle_deg=34.0, min_faces=1500):
    fa, fb = mesh.face_adjacency.T
    dot = (mesh.face_normals[fa] * mesh.face_normals[fb]).sum(1)
    ang = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    smooth = ang < angle_deg
    root = union_find(fa[smooth], fb[smooth], len(mesh.faces))

    u, inv, counts = np.unique(root, return_inverse=True, return_counts=True)
    cents = mesh.triangles_center
    c_reg = np.array([cents[inv == k].mean(0) for k in range(len(u))])

    for child in np.where(counts < min_faces)[0]:
        d = np.linalg.norm(c_reg - c_reg[child], axis=1)
        d[child] = np.inf
        par = int(np.argmin(d))
        inv[inv == child] = par
        counts[par] += counts[child]
        counts[child] = 0

    reg_of = np.unique(inv, return_inverse=True)[1]
    keep = [int(c) for c in counts if int(c) > 0]
    return reg_of, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="E:/poc/out/mesh/chair.obj")
    ap.add_argument("--report", default="E:/poc/reports/step3_ransac.json")
    ap.add_argument("--out", default="E:/poc/out/exploded.png")
    ap.add_argument("--angle", type=float, default=34.0)
    ap.add_argument("--explode", type=float, default=0.34)
    ap.add_argument("--elev", type=float, default=26.0)
    ap.add_argument("--azim", type=float, default=-52.0)
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()

    mesh = trimesh.load(args.mesh, force="mesh")
    mesh.fix_normals()
    verts = mesh.vertices.astype(np.float64)
    verts_c = verts - verts.mean(0)
    scale = max(mesh.extents)
    verts_u = verts_c / scale

    s3 = json.load(open(args.report, encoding="utf-8"))
    pca = np.asarray(s3["pca_axes"]).T
    verts_u = verts_u @ pca

    nf = len(mesh.faces)
    reg_of, faces_per_region = segment_regions(mesh, args.angle)
    n_reg = int(reg_of.max()) + 1

    cents = mesh.triangles_center
    c_all = cents.mean(0)
    r_max = max(1e-9, float(np.linalg.norm(verts_u, axis=1).max()))

    fig = plt.figure(figsize=(8.2, 8.2))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    view_dir = np.array([1.0, 1.0, 1.2])
    verts_e = verts_u.copy()

    for k in range(n_reg):
        sel = np.where(reg_of == k)[0]
        ck = cents[sel].mean(0)
        d = ck - c_all
        r = np.linalg.norm(d)
        if r < 1e-9:
            d = np.array(pca[:, 0])
            r = 1.0
        spread = 0.35 + 0.65 * (r / r_max)
        shift = d / r * (args.explode * scale) * spread
        vids = np.unique(mesh.faces[sel])
        verts_e[vids] += shift
        ax.plot(
            [ck[0], ck[0] + shift[0]],
            [ck[1], ck[1] + shift[1]],
            [ck[2], ck[2] + shift[2]],
            ls="--", color="gray", lw=0.7, alpha=0.8,
        )
        f = k / max(1, n_reg - 1)
        base = (0.32 - 0.22 * f, 0.44 - 0.30 * f, 0.62 - 0.30 * f)
        shaded(ax, verts_e, mesh.faces[sel], mesh.face_normals[sel], view_dir, base, edge_alpha=0.0)

    ax.view_init(elev=args.elev, azim=args.azim)
    autosquare(ax, verts_u, pad=2.0)

    fig.savefig(args.out, dpi=args.dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("EXPLODED saved", args.out, "regions", n_reg)

    (Path(args.out).with_suffix(".json")).write_text(
        json.dumps(
            {
                "method": "region_grow_smooth(dihedral)",
                "angle_deg": args.angle,
                "explode_scale": args.explode,
                "n_regions": n_reg,
                "faces_per_region": faces_per_region,
                "normalized_only": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("EXPLODED json saved", Path(args.out).with_suffix(".json"))


if __name__ == "__main__":
    main()