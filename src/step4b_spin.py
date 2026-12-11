import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from PIL import Image

from mesh_render import autosquare, camera_dir, save_gif, shaded

BASE = (0.16, 0.30, 0.55)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="E:/poc/out/mesh/chair.obj")
    ap.add_argument("--report", default="E:/poc/reports/step3_ransac.json")
    ap.add_argument("--out", default="E:/poc/out/spin")
    ap.add_argument("--frames", type=int, default=36)
    ap.add_argument("--elev", type=float, default=22.0)
    ap.add_argument("--dpi", type=int, default=110)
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

    n = args.frames
    elev, dpi = args.elev, args.dpi
    for i in range(n):
        azim = float((i * 360.0) / n)
        fig = plt.figure(figsize=(4.4, 4.4))
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
        shaded(ax, verts_u, mesh.faces, mesh.face_normals, camera_dir(elev, azim), BASE)
        ax.view_init(elev=elev, azim=azim)
        autosquare(ax, verts_u)
        path = out / ("frame_%02d.png" % i)
        fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(fig)
        print("SPIN frame", i, path)

    frames = [np.asarray(Image.open(out / ("frame_%02d.png" % i)).convert("RGB")) for i in range(n)]
    gif = save_gif(frames, out / "spin.gif", duration_ms=55)
    print("GIF saved", gif)

    cols = 6
    rows = int(np.ceil(n / cols))
    th = 220
    tw = th
    sheet = Image.new("RGB", (cols * tw, rows * th), "white")
    for i, f in enumerate(frames):
        im = Image.fromarray(f).resize((tw, th))
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    contact = Path(args.out).parent / "spin_contact.png"
    sheet.save(contact)
    print("CONTACT saved", contact)


if __name__ == "__main__":
    main()