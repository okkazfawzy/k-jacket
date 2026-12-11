import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

import ezdxf

from mesh_render import alpha_shell, simplify_polyline, trace_all

LAYOUT_QUAD = {"plan": (0, 1), "elevation": (0, 0), "side": (1, 0), "isometric": (1, 1)}
TITLES = {
    "plan": "PLAN (TOP)",
    "elevation": "ELEVATION (FRONT)",
    "side": "SIDE (RIGHT)",
    "isometric": "ISOMETRIC",
}
CREASE_ANGLE = 30.0
CREASE_MIN_LEN = 0.025


def view_basis(direction):
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    if abs(d[1]) > 0.9:
        ref = np.array([0.0, 0.0, 1.0])
    elif abs(d[2]) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])
    right = np.cross(d, ref)
    right = right / np.linalg.norm(right)
    up = np.cross(d, right)
    return np.stack([right, up])  # 2x3


def project_geometry(mesh, direction, verts):
    basis = view_basis(direction)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)

    normals = mesh.face_normals
    faces = np.asarray(mesh.faces)
    fa, fb = mesh.face_adjacency.T
    ea = mesh.face_adjacency_edges

    nva = normals[fa] @ d
    nvb = normals[fb] @ d

    dot = (normals[fa] * normals[fb]).sum(1)
    ang = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    front = np.maximum(nva, nvb) > 1e-6
    elen = np.linalg.norm(verts[ea[:, 0]] - verts[ea[:, 1]], axis=1)
    cre = ea[front & (ang > CREASE_ANGLE) & (elen > CREASE_MIN_LEN)]

    pts2d = verts @ basis.T
    ext_s = pts2d.max(0) - pts2d.min(0)
    alpha = 0.3 * max(float(ext_s.max()), 1e-9)
    loops = alpha_shell(pts2d, alpha)

    chains = []
    for cyc in trace_all(cre):
        pts = verts[cyc] @ basis.T
        if len(pts) >= 2:
            chains.append(pts)

    return loops, chains


def fit_scale(pts_all, scale, pad=1.0):
    if len(pts_all) == 0:
        return 0.0, np.zeros(2), scale
    mn, mx = pts_all.min(0), pts_all.max(0)
    extent = mx - mn
    s = min(
        (scale - 2 * pad) / max(extent[0], 1e-9),
        (scale - 2 * pad) / max(extent[1], 1e-9),
    )
    return s, (mn + mx) / 2, extent


def fit_box(pts, bx, by, pad):
    ext = pts.max(0) - pts.min(0)
    s = min(
        (bx - 2 * pad) / max(ext[0], 1e-9),
        (by - 2 * pad) / max(ext[1], 1e-9),
    )
    return s, (pts.max(0) + pts.min(0)) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="E:/poc/out/mesh/chair.obj")
    ap.add_argument("--report", default="E:/poc/reports/step3_ransac.json")
    ap.add_argument("--images", nargs="+", default=["data/input/chair.png"])
    ap.add_argument("--out-dir", default="E:/poc/out")
    ap.add_argument("--profile", default=None)
    args = ap.parse_args()

    images = list(args.images)
    mode = "quad" if len(images) >= 3 else "single"
    names = list(LAYOUT_QUAD) if mode == "quad" else ["isometric"]

    OUT_VIEWS = Path(args.out_dir) / "views"
    OUT_DXF = Path(args.out_dir) / "dxf"
    OUT_VIEWS.mkdir(parents=True, exist_ok=True)
    OUT_DXF.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(args.mesh, force="mesh")
    mesh.fix_normals()
    verts = mesh.vertices.astype(np.float64)

    centroid = verts.mean(0)
    verts_c = verts - centroid
    scale = max(mesh.extents)
    verts_u = verts_c / scale

    s3 = json.load(open(args.report, encoding="utf-8"))
    pca = np.asarray(s3["pca_axes"]).T
    verts_u = verts_u @ pca

    # single drafting canvas, third-angle layout:
    #  elevation(front) bottom-left, side bottom-right, plan above front, iso top-right
    if mode == "quad":
        box = (3.6, 2.3)
        centers = {
            "elevation": (-2.25, -1.15),
            "side": (2.25, -1.15),
            "plan": (-2.25, 1.35),
            "isometric": (2.25, 1.35),
        }
    else:
        box = (6.0, 4.0)
        centers = {"isometric": (0.0, 0.0)}

    views = {}
    exts = verts_u.max(0) - verts_u.min(0)
    ax = int(np.argmax(exts))
    E = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    decl = {"plan": E[ax], "elevation": E[(ax + 1) % 3], "side": E[(ax + 2) % 3]}
    for name in names:
        direction = decl.get(name, np.array([1.0, 1.0, 1.5]))
        loops, chains = project_geometry(mesh, direction, verts_u)

        allp = np.vstack(loops + chains) if (loops or chains) else np.zeros((0, 2))
        ext = (allp.max(0) - allp.min(0)) if allp.size else np.zeros(2)
        emax = max(float(ext.max()), 1e-9)
        tol = 0.006 * emax

        loops = [simplify_polyline(p, tol) for p in loops if len(p) >= 3]
        loops = [p for p in loops if np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) > 0.03 * emax]
        loops.sort(key=lambda p: -np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        loops = loops[:15]

        chains = [simplify_polyline(p, tol) for p in chains if len(p) >= 2]
        chains.sort(key=lambda p: -np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        chains = chains[:120]

        views[name] = {
            "outline": [p.tolist() for p in loops],
            "creases": [p.tolist() for p in chains],
        }
        (OUT_VIEWS / ("view_" + name + ".json")).write_text(
            json.dumps(views[name], indent=1), encoding="utf-8"
        )
        print("VIEW", name, "outline_loops", len(loops), "crease_paths", len(chains))

    if mode == "quad":
        if args.profile and Path(args.profile).exists():
            prof = json.load(open(args.profile, encoding="utf-8"))
            rings = [(float(r), float(z)) for r, z in prof["rings"]]
            zmin = min(z for _, z in rings)
            L = max(z for _, z in rings) - zmin
            stair = [(r / L, (z - zmin) / L) for r, z in rings]
            right = [[rn, un] for rn, un in stair if rn >= 0]
            left = [[-rn, un] for rn, un in reversed(right)]
            sil_path = [p for p in right + left if p[1] >= 0 and p[1] <= 1.0 + 1e-9]
            views["elevation"]["outline"] = [sil_path]
            views["side"]["outline"] = [[p[:] for p in sil_path]]
            views["elevation"]["creases"] = []
            views["side"]["creases"] = []
            radii = sorted({round(r / L, 6) for r, _ in rings if r > 1e-9})
            outer = max(radii)
            th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            views["plan"]["creases"] = [
                [(float(np.cos(t) * rr), float(np.sin(t) * rr)) for t in th]
                for rr in radii
                if rr < outer - 1e-6
            ]
            print("PROFILE outline + plan circles rendered (canonical)")
        else:
            prof = views["elevation"]["creases"] + views["side"]["creases"]
            radii = []
            for c in prof:
                p = np.asarray(c)
                if p.ndim != 2 or len(p) < 2:
                    continue
                span_v = float(abs(p[:, 1].max() - p[:, 1].min()))
                if span_v < 1e-6:
                    r = float(np.abs(p[:, 0]).max())
                    if 1e-4 < r < 0.98:
                        radii.append(r)
            radii.sort()
            merged = []
            for r in radii:
                if not merged or abs(r - merged[-1]) > 5e-3:
                    merged.append(r)
            th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            for r in merged:
                views["plan"]["creases"].append(
                    [(float(np.cos(t) * r), float(np.sin(t) * r)) for t in th]
                )
            views["plan"]["creases"].sort(
                key=lambda c: -np.linalg.norm(np.asarray(c).max(0) - np.asarray(c).min(0))
            )
            views["plan"]["creases"] = views["plan"]["creases"][:120]

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    doc.layers.add("SILHOUETTE", color=7)
    doc.layers.add("EDGE", color=8)
    doc.layers.add("CENTER", color=3)
    doc.layers.add("TEXT", color=2)
    doc.units = ezdxf.units.MM
    if "CENTER" not in doc.linetypes:
        doc.linetypes.add("CENTER", pattern=[1.25, -0.25, 0.25, -0.25])

    ortho = ["plan", "elevation", "side"] if mode == "quad" else []
    bx, by = box
    pad = 0.28
    s_shared = None
    if mode == "quad":
        ss = []
        for name in names:
            loops = [np.asarray(p) for p in views[name]["outline"]]
            chains = [np.asarray(p) for p in views[name]["creases"]]
            allp = np.vstack(loops + chains) if (loops or chains) else np.zeros((0, 2))
            ss.append(fit_box(allp, bx, by, pad)[0])
        s_shared = min(ss)

    centerlines = {}
    for name in ortho:
        bb = np.asarray(views[name]["outline"][0])
        if name == "plan":
            rd = float((bb[:, 0].max() - bb[:, 0].min()) / 2)
            centerlines[name] = [
                [[-rd, 0], [rd, 0]],
                [[0, -rd], [0, rd]],
            ]
        else:
            y0, y1 = float(bb[:, 1].min()), float(bb[:, 1].max())
            yd = (y1 - y0) * 0.06
            centerlines[name] = [[[0, y0 - yd], [0, y1 + yd]]]

    views_out = {}
    for name in names:
        loops = [np.asarray(p) for p in views[name]["outline"]]
        chains = [np.asarray(p) for p in views[name]["creases"]]
        allp = np.vstack(loops + chains) if (loops or chains) else np.zeros((0, 2))
        if s_shared is not None:
            s = s_shared
            center = np.zeros(2)
        else:
            s, center = fit_box(allp, bx, by, pad)

        def place(poly):
            return (poly - center) * s

        cx, cy = centers[name]
        placed_l, placed_c = [], []
        for p in loops:
            q = place(p) + np.array([cx, cy])
            pts2d = [(float(x), float(y)) for x, y in q]
            msp.add_lwpolyline(pts2d, close=True, dxfattribs={"layer": "SILHOUETTE"})
            placed_l.append(q.tolist())
        for p in chains:
            q = place(p) + np.array([cx, cy])
            if len(q) >= 2:
                pts2d = [(float(x), float(y)) for x, y in q]
                msp.add_lwpolyline(pts2d, close=False, dxfattribs={"layer": "EDGE"})
            placed_c.append(q.tolist())
        views_out[name] = {
            "outline": placed_l,
            "creases": placed_c,
            "center": center.tolist(),
            "position": [cx, cy],
            "scale": s,
        }
        placed_cl = []
        for cl in centerlines.get(name, []):
            q = place(np.asarray(cl, dtype=float)) + np.array([cx, cy])
            p0, p1 = (float(q[0][0]), float(q[0][1])), (float(q[1][0]), float(q[1][1]))
            msp.add_line(p0, p1, dxfattribs={"layer": "CENTER", "linetype": "CENTER"})
            placed_cl.append(q.tolist())
        views_out[name]["centerlines"] = placed_cl
        msp.add_text(
            TITLES[name], height=0.07, dxfattribs={"layer": "TEXT"}
        ).set_placement((cx - 0.4, cy + by / 2 + 0.10))

    _acc = []
    for v in views_out.values():
        for poly in v["outline"]:
            _acc.append(np.asarray(poly))
    allpts = np.vstack(_acc) if _acc else np.zeros((0, 2))
    mn, mx = allpts.min(0), allpts.max(0)

    dxf_path = OUT_DXF / (("views_" + mode + ".dxf") if mode == "single" else "views.dxf")
    doc.saveas(str(dxf_path))
    print("DXF saved", dxf_path)

    (OUT_VIEWS / "_layout.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "view_names": names,
                "input_images": images,
                "views": views_out,
                "quad_extent": [mn.tolist(), mx.tolist()],
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    print("MODE", mode, "views", names)


if __name__ == "__main__":
    main()