import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", default=None)
_args = ap.parse_args()

ROOT = Path("E:/poc")
TITLES = {
    "plan": "PLAN (TOP)",
    "elevation": "ELEVATION (FRONT)",
    "side": "SIDE (RIGHT)",
    "isometric": "ISOMETRIC",
}
LAYOUT_QUAD = {"plan": (0, 1), "elevation": (0, 0), "side": (1, 0), "isometric": (1, 1)}

vlm = json.load(open(ROOT / "reports/step1b_vlm.json", encoding="utf-8"))
s3 = json.load(open(ROOT / "reports/step3_ransac.json", encoding="utf-8"))
layout = json.load(open(ROOT / "out/views/_layout.json", encoding="utf-8"))
mode = layout["mode"]
names = layout["view_names"]
images = layout["input_images"]
n_img = len(images)

_ctx = None
if (ROOT / "reports/context.json").exists():
    _ctx = json.load(open(ROOT / "reports/context.json", encoding="utf-8"))
_mesh_name = (_ctx or {}).get("mesh_name") or "chair.obj"

_mesh_path = (_args.mesh or (_ctx.get("mesh") if _ctx else None)) or ("out/mesh/" + _mesh_name)
if not str(_mesh_path).lower().endswith(".obj"):
    _mesh_path = "out/mesh/" + _mesh_name
_mesh = trimesh.load(ROOT / _mesh_path, force="mesh")
_mesh.fix_normals()
_verts_u = ((_mesh.vertices.astype(np.float64) - _mesh.vertices.astype(np.float64).mean(0))
            / max(_mesh.extents))
_verts_u = _verts_u @ np.asarray(s3["pca_axes"]).T
_ISOPATH = ROOT / "out/iso_solid.png"
from mesh_render import save_solid

save_solid(_ISOPATH, _verts_u, _mesh.faces, _mesh.face_normals, elev=22.0, azim=-52.0, dpi=110)


def draw_view(ax, v):
    for cl in v.get("centerlines", []):
        p = np.asarray(cl)
        if len(p) >= 2:
            ax.plot(p[:, 0], p[:, 1], color="#3a6ea5", lw=0.8, ls="--")
    for poly in v["creases"]:
        p = np.asarray(poly)
        if len(p) >= 2:
            ax.plot(p[:, 0], p[:, 1], color="#8a8a8a", lw=0.7)
    for poly in v["outline"]:
        p = np.asarray(poly)
        if len(p) >= 2:
            ax.plot(p[:, 0], p[:, 1], color="black", lw=1.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)


def tile(ax, img_path, title):
    try:
        im = Image.open(img_path)
        if im.mode != "RGB":
            im = im.convert("RGB")
        ax.imshow(np.asarray(im))
    except Exception:
        ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    ax.set_title(title, fontsize=7, pad=2)


FR, FT, FB = 0.975, 0.96, 0.03
DR = 0.955  # drawing area right
DL = 0.045  # drawing area left
DT = 0.912  # drawing area top
DB = 0.185  # drawing area bottom
TB_L, TB_R = 0.685, FR - 0.022  # title block box
STRIP = np.linspace(DL, 0.67, 5)[:-1]  # 4 mini panels bottom-left

fig = plt.figure(figsize=(13.6, 9.0))
fig.patches.extend(
    [
        plt.Rectangle((FR - 0.975, FB), FR - 0.975 + 0.975 - FR, FT - FB, transform=fig.transFigure,
                      fill=False, ec="black", lw=1.4, zorder=0),
        plt.Rectangle((DL - 0.012, DB - 0.012), DR - DL + 0.024, DT - DB + 0.024,
                      transform=fig.transFigure, fill=False, ec="black", lw=0.7, zorder=0),
    ]
)
fig.suptitle("MECHANICAL SHEET — AUTO-GENERATED FROM PHOTO (PoC)", fontsize=12, fontweight="bold", y=0.985)

if mode == "quad":
    order = ["elevation", "side", "plan", "isometric"]
    ax = fig.add_axes([DL, DB, DR - DL, DT - DB])
    for name in order:
        draw_view(ax, layout["views"][name])
    ax.set_xlim(-4.7, 4.7)
    ax.set_ylim(-2.8, 3.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    for name in order:
        bb = np.asarray(layout["views"][name]["outline"][0])
        ax.text(
            float(bb[:, 0].min()), float(bb[:, 1].max()) + 0.16,
            TITLES[name], fontsize=9, ha="left", va="bottom", weight="bold",
        )
else:
    x0, y0 = DL + 0.015, DB + 0.02
    w, h = DR - DL - 0.03, DT - DB - 0.05
    ax = fig.add_axes([x0, y0, w, h])
    draw_view(ax, layout["views"]["isometric"])
    ax.set_title("ISOMETRIC (drafting) — single-photo mode", fontsize=10)

cell_w = (0.67 - DL) / 4.0
if mode == "quad":
    panels = [
        ("photo", ROOT / images[0].replace("\\", "/"), "INPUT PHOTO"),
        ("solid", _ISOPATH, "SOLID (shaded)"),
        ("exploded", ROOT / "out/exploded.png", "EXPLODED VIEW"),
        ("spin", ROOT / "out/spin/frame_20.png", "360\u00b0 spin"),
    ]
else:
    panels = [
        ("photo", ROOT / images[0].replace("\\", "/"), "INPUT PHOTO"),
        ("solid", _ISOPATH, "SOLID (shaded)"),
        ("spin", ROOT / "out/spin/frame_24.png", "360\u00b0 spin"),
        ("exploded", ROOT / "out/exploded.png", "EXPLODED VIEW"),
    ]
for i, (kind, path, title) in enumerate(panels):
    ax = fig.add_axes([STRIP[i], 0.022, cell_w - 0.035, 0.135])
    tile(ax, path, title)

rat = s3["dims_ratios_%"]
conf = s3["confidence_layers"]
tb = fig.add_axes([TB_L, 0.02, TB_R - TB_L, 0.16]); tb.set_xlim(0, 1); tb.set_ylim(0, 1)
tb.axis("off"); tb.set_frame_on(False)
tb.add_patch(plt.Rectangle((0, 0), 1, 1, transform=tb.transAxes, fill=False, ec="black", lw=1.0))
rows = [
    ("PART", str(vlm.get("part_type"))),
    ("DIMS", "H %s / W %s / D %s (norm)" % (round(rat[0], 1), round(rat[1], 1), round(rat[2], 1))),
    ("MATERIAL", str(vlm.get("material_hint"))),
    ("CONF", "VLM %s RAN %s STD %s FIN %s" % (conf["vlm"], conf["ransac"], conf["standard_sizes"], conf["final"])),
    ("MODE", "%d img -> %s" % (n_img, ("4-view" if mode == "quad" else "single ISO"))),
    ("SCALE", "NORMALIZED (no Aruco) +WARN"),
]
nrow = len(rows) + 1
for i, (k, val) in enumerate(rows):
    y = 1.0 - (i + 1) / nrow
    tb.text(0.02, y + 0.018, k, fontsize=7.5, ha="left", va="top", family="monospace", fontweight="bold")
    tb.text(0.34, y + 0.018, val, fontsize=7.5, ha="left", va="top", family="monospace")
    tb.plot([0.02, 0.98], [y, y], color="#bbbbbb", lw=0.4)
tb.text(0.02, 0.992, "GENERATED " + datetime.now().strftime("%Y-%m-%d %H:%M"), fontsize=6.5,
        ha="left", va="top", family="monospace")

sheet = ROOT / "out/sheet.png"
fig.savefig(sheet, dpi=150, facecolor="white")
plt.close(fig)
print("SHEET saved", sheet, sheet.stat().st_size, "bytes")

report = {
    "pipeline": [
        "step0_env", "step1b_vlm", "step2_mesh(triposr)", "step3_ransac",
        "step4_views", "step4b_spin", "step4c_explode", "step5_report",
    ],
    "generated": datetime.now().isoformat(),
    "input_mode": mode,
    "n_input_images": n_img,
    "input_images": images,
    "source_image": images[0],
    "part_type_vlm": vlm.get("part_type"),
    "material_hint": vlm.get("material_hint"),
    "notes_vlm": vlm.get("notes"),
    "units": "normalized_mm (NO Aruco reference in photo) — ratio-accurate only, +WARNING",
    "dims_normalized_largest_100": {
        "axis_max": round(float(rat[0]), 2),
        "axis_mid": round(float(rat[1]), 2),
        "axis_min": round(float(rat[2]), 2),
    },
    "holes": s3["holes"],
    "features": s3["features"],
    "confidence_layers": conf,
    "final_confidence": conf["final"],
    "deliverables": {
        "sheet_png": "out/sheet.png",
        "views_dxf": "out/dxf/views.dxf",
        "views_dxf_single": "out/dxf/views_single.dxf",
        "spin_gif": "out/spin/spin.gif",
        "spin_contact": "out/spin_contact.png",
        "exploded_png": "out/exploded.png",
        "exploded_json": "out/exploded.json",
        "mesh_obj": "out/mesh/" + _mesh_name,
    },
    "warnings": [
        "units normalized only; aruco reference not present -> no absolute mm",
    ],
}
(ROOT / "reports/report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
print("REPORT saved", ROOT / "reports/report.json")