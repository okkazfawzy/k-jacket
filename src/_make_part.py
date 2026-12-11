import json
from pathlib import Path

import numpy as np
import trimesh

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from mesh_render import autosquare, camera_dir, shaded

PARTS = {
    "flange_stepped": np.array(
        [
            [0.00, 0.00],
            [0.45, 0.00],
            [0.45, 0.50],
            [0.90, 0.50],
            [0.90, 1.80],
            [1.30, 1.80],
            [1.30, 3.20],
            [0.45, 3.20],
            [0.45, 4.80],
            [0.00, 4.80],
        ],
        dtype=float,
    )
}


def lathe(profile, res=64):
    rings = []
    for r, z in profile:
        if r < 1e-9:
            rings.append(np.array([[0.0, 0.0, z]]))
        else:
            th = np.linspace(0.0, 2.0 * np.pi, res, endpoint=False)
            rings.append(np.column_stack([r * np.cos(th), r * np.sin(th), np.full(res, z)]))

    lens = [len(r) for r in rings]
    offs = np.concatenate([[0], np.cumsum(lens)]).astype(int)
    verts = np.vstack(rings)

    faces = []
    for k in range(len(rings) - 1):
        nA, nB = lens[k], lens[k + 1]
        base = offs[k]
        if nA == 1 and nB == 1:
            continue
        if nA == 1:
            for i in range(nB):
                faces.append([base, base + nA + i, base + nA + ((i + 1) % nB)])
        elif nB == 1:
            for i in range(nA):
                faces.append([base + i, base + ((i + 1) % nA), base + nA])
        else:
            for i in range(nA):
                faces.append([base + i, base + nA + i, base + (i + 1) % nA])
                faces.append([base + nA + i, base + nA + (i + 1) % nB, base + (i + 1) % nA])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    mesh.fix_normals()
    return mesh


PHOTO_VIEWS = {
    "front": {"elev": 8.0, "azim": 30.0},
    "three_quarter": {"elev": 22.0, "azim": -38.0},
    "top": {"elev": 72.0, "azim": -15.0},
}


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="flange_stepped")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--out-obj", default="E:/poc/out/mesh/flange_stepped.obj")
    ap.add_argument("--photos", default="E:/poc/data/input/flange_stepped")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    profile = PARTS[args.part]
    mesh = lathe(profile, res=args.res)
    mesh.process(validate=True)
    mesh.fix_normals()

    verts = mesh.vertices.astype(np.float64)
    verts_c = verts - verts.mean(0)
    v_u = verts_c / max(mesh.extents)

    (Path(args.out_obj).parent).mkdir(parents=True, exist_ok=True)
    mesh.export(args.out_obj)

    out = Path(args.photos)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, cfg in PHOTO_VIEWS.items():
        fig = plt.figure(figsize=(5.0, 5.0))
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
        vd = camera_dir(cfg["elev"], cfg["azim"])
        shaded(ax, v_u, mesh.faces, mesh.face_normals, vd, (0.18, 0.32, 0.58))
        ax.view_init(elev=cfg["elev"], azim=cfg["azim"])
        autosquare(ax, v_u)
        path = out / ("%s.png" % name)
        fig.savefig(path, dpi=args.dpi, facecolor="white")
        plt.close(fig)
        written.append(str(path))
        print("PHOTO", path)

    open_edges = 0
    e = np.sort(
        np.column_stack([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]).reshape(-1, 2),
        axis=1,
    )
    u, cnt = np.unique(e, axis=0, return_counts=True)
    open_edges = int((cnt == 1).sum())

    print("PART", args.part, "verts", len(mesh.vertices), "faces", len(mesh.faces),
          "watertight", mesh.is_watertight, "open_edges", open_edges)
    (Path(args.photos) / "_manifest.json").write_text(
        json.dumps({"part": args.part, "photos": written, "watertight": bool(mesh.is_watertight)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()