import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import trimesh

from mesh_render import autosquare, camera_dir, shaded

BASE = (0.16, 0.30, 0.55)

VIEWS = {
    "front": {"elev": 8.0, "azim": 0.0},
    "side": {"elev": 8.0, "azim": 90.0},
    "iso": {"elev": 22.0, "azim": -52.0},
    "top": {"elev": 78.0, "azim": -30.0},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="E:/poc/out/mesh/chair.obj")
    ap.add_argument("--report", default="E:/poc/reports/step3_ransac.json")
    ap.add_argument("--out", default="E:/poc/out/demo/photos_quad")
    ap.add_argument("--views", nargs="+", default=["front", "side", "iso"])
    ap.add_argument("--dpi", type=int, default=170)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(args.mesh, force="mesh")
    mesh.fix_normals()
    verts = mesh.vertices.astype(np.float64)
    verts_c = verts - verts.mean(0)
    verts_u = verts_c / max(mesh.extents)

    s3 = json.load(open(args.report, encoding="utf-8"))
    pca = np.asarray(s3["pca_axes"]).T
    verts_u = verts_u @ pca

    written = []
    for name in args.views:
        cfg = VIEWS[name]
        fig = plt.figure(figsize=(4.6, 4.6))
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
        view_dir = camera_dir(cfg["elev"], cfg["azim"])
        shaded(ax, verts_u, mesh.faces, mesh.face_normals, view_dir, BASE)
        ax.view_init(elev=cfg["elev"], azim=cfg["azim"])
        autosquare(ax, verts_u)
        path = out / (name + ".png")
        fig.savefig(path, dpi=args.dpi, facecolor="white")
        plt.close(fig)
        written.append(str(path))
        print("DEMO VIEW", path)

    (Path(args.out) / "_manifest.json").write_text(
        json.dumps({"synthetic": True, "from_mesh": args.mesh, "views": written}, indent=2),
        encoding="utf-8",
    )
    print("WRITTEN", written)


if __name__ == "__main__":
    main()