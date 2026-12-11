import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "E:/poc/out/cad")
lay = json.load(open(OUT / "layout.json", encoding="utf-8"))
W, H = lay["page_mm"]


def parse_path(d):
    toks = re.findall(r"[MLQ]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", d)
    i = 0
    n = len(toks)
    curves = []
    cur = None
    prev_ctrl = None

    def sample_quad(p0, c, p1, k=10):
        t = np.linspace(0, 1, k)[:, None]
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1

    while i < n:
        if toks[i] in ("M", "L", "Q"):
            cmd = toks[i]
            i += 1
        elif cur is None:
            i += 1
            continue
        else:
            cmd = "L"
        if cmd == "M":
            if i + 1 >= n:
                i += 1
                continue
            x, y = float(toks[i]), float(toks[i + 1])
            i += 2
            cur = np.array([x, y])
            curves.append([cur.copy()])
        elif cmd == "L":
            if i + 1 >= n:
                i += 1
                continue
            x, y = float(toks[i]), float(toks[i + 1])
            i += 2
            cur = np.array([x, y])
            if not curves:
                curves.append([])
            curves[-1].append(cur.copy())
            prev_ctrl = None
        else:  # Q (TechDraw emits one quadratic per Q token)
            if i + 3 < n:
                cx, cy, x, y = (float(toks[i]), float(toks[i + 1]),
                                float(toks[i + 2]), float(toks[i + 3]))
                i += 4
                pts = sample_quad(cur, np.array([cx, cy]), np.array([x, y]))
                if len(curves[-1]) and np.allclose(curves[-1][-1], pts[0]):
                    curves[-1].pop()
                curves[-1].extend(pts)
                cur = np.array([x, y])
            else:
                i += 2
    return curves


def parse_svg(path):
    txt = path.read_text(encoding="utf-8")
    groups = []  # (hidden:bool, [curves])
    for gm in re.finditer(r"<g([^>]*)>(.*?)</g>", txt, re.S):
        attr, body = gm.group(1), gm.group(2)
        mw = re.search(r"stroke-width=\"([\d.]+)\"", attr)
        sw = float(mw.group(1)) if mw else 0.7
        curves = []
        for pm in re.finditer(r"d=\"([^\"]+)\"", body):
            curves.extend(parse_path(pm.group(1)))
        for cm in re.finditer(
                r"<circle\s+cx\s*=\s*\"([-\d.eE]+)\"\s+cy\s*=\s*\"([-\d.eE]+)\"\s+r\s*=\s*\"([-\d.eE]+)\"", body):
            cx, cy, r = float(cm.group(1)), float(cm.group(2)), float(cm.group(3))
            th = np.linspace(0, 2 * np.pi, 90)
            circ = np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], 1)
            curves.append(circ)
        groups.append((sw < 0.6, curves))
    return groups


def view_pts_on_page(v, crv):
    mb = v["model_bbox"]
    cx = (mb[0] + mb[2]) / 2
    cy = (mb[1] + mb[3]) / 2
    s = v["scale"]
    p = np.asarray(crv, float)
    if p.ndim != 2 or len(p) < 2:
        return []
    return [np.column_stack([
        v["x"] + (p[:, 0] - cx) * s,
        v["y"] + (p[:, 1] - cy) * s,
    ])]


fig, ax = plt.subplots(figsize=(W / 25.4, H / 25.4), dpi=160)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.invert_yaxis()


def hatch_polygon(axp, poly, spacing=11.0, angle_deg=45.0, lw=0.4):
    ang = np.deg2rad(angle_deg)
    du = np.array([np.cos(ang), np.sin(ang)])
    dv = np.array([-np.sin(ang), np.cos(ang)])
    u = poly @ du
    vv = poly @ dv
    umin, umax, vmin, vmax = u.min(), u.max(), vv.min(), vv.max()
    n = len(poly)
    v = vmin - (vmax - vmin)
    while v <= vmax + (vmax - vmin):
        pts = []
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            av, bv = a @ dv, b @ dv
            if min(av, bv) - v <= 1e-9 and max(av, bv) - v >= -1e-9 and abs(bv - av) > 1e-12:
                t = np.clip((v - av) / (bv - av), 0.0, 1.0)
                pts.append(a + t * (b - a))
        if pts:
            pts.sort(key=lambda p: p @ du)
            for k in range(0, len(pts) - 1, 2):
                axp.plot([pts[k][0], pts[k + 1][0]], [pts[k][1], pts[k + 1][1]],
                         color="black", lw=lw)
        v += spacing


for name, v in lay["views"].items():
    ggroups = parse_svg(OUT / v["svg"])
    solid_hidden = v.get("solid_hidden", False)
    for hidden, curves in ggroups:
        ishid = hidden and not solid_hidden
        for crv in curves:
            pp = view_pts_on_page(v, crv)
            if pp and len(pp[0]) >= 2:
                ax.plot(pp[0][:, 0], pp[0][:, 1], color="black",
                        lw=0.6 if ishid else 1.2,
                        ls=(0, (5, 3)) if ishid else "solid")

    mb = v["model_bbox"]
    s = v["scale"]
    bx0 = v["x"] + (mb[0] - (mb[0] + mb[2]) / 2) * s
    by0 = v["y"] + (mb[1] - (mb[1] + mb[3]) / 2) * s
    bw = (mb[2] - mb[0]) * s
    bh = (mb[3] - mb[1]) * s
    ax.text(bx0, by0 - 2.2, v["title"], fontsize=8, weight="bold",
            ha="left", va="bottom", family="DejaVu Sans")

    if v.get("rings"):
        rings = v["rings"]
        zc = (max(z for _, z in rings) + min(z for _, z in rings)) / 2.0
        poly = [[float(r), float(z) - zc] for (r, z) in rings]
        for (r, z) in reversed(rings[1:-1]):
            poly.append([-float(r), float(z) - zc])
        ppoly = view_pts_on_page(v, poly)
        if ppoly:
            hatch_polygon(ax, np.asarray(ppoly[0]))

    if name == "Front":
        xl = v["x"]
        y0 = v["y"] - bh / 2.0 - 9
        y1 = v["y"] + bh / 2.0 + 9
        ax.plot([xl, xl], [y0, y1], color="black", lw=0.8, ls=(0, (9, 5)))
        for yy in (y0, y1):
            ax.plot([xl, xl + 6], [yy, yy], color="black", lw=0.9)
            ax.plot([xl + 6, xl + 12, xl + 6], [yy - 2.6, yy, yy + 2.6],
                    color="black", lw=0.9)
            ax.text(xl + 13, yy, "A", fontsize=9, weight="bold", va="center", ha="left")
    else:
        ax.plot([v["x"] - bw / 2 - 6, v["x"] + bw / 2 + 6], [v["y"], v["y"]],
                color="#2f6db5", lw=0.7, ls=(0, (10, 5)))
        ax.plot([v["x"], v["x"]], [v["y"] - bh / 2 - 5, v["y"] + bh / 2 + 5],
                color="#2f6db5", lw=0.7, ls=(0, (10, 5)))

ax.plot([0, W, W, 0, 0], [0, 0, H, H, 0], color="black", lw=1.6)
ax.plot([8, W - 8, W - 8, 8, 8], [8, 8, H - 8, H - 8, 8], color="black", lw=0.8)

tb = [(W - 170, 0), (W, 0), (W, 34), (W - 170, 34)]  # title block bottom-right
ax.plot([c[0] for c in tb] + [tb[0][0]], [c[1] for c in tb] + [tb[0][1]],
        color="black", lw=0.8)
rows = ["PART", "flange_stepped", "PROJECTION", "First angle (ISO)", "SCALE", "1:%.1f" % lay["views"]["Front"]["scale"]]
for i, (k, val) in enumerate(zip(rows[::2], rows[1::2])):
    yy = 34 - i * 8.5
    ax.text(W - 168, yy - 6, k + " : " + val, fontsize=7, family="monospace")

ax.text(W / 2, 3.2, "TECHNICAL DRAWING — FreeCAD/TechDraw (OCCT HLR) — auto from photo PoC",
        fontsize=8, ha="center", va="top", weight="bold")

ax.set_xticks([])
ax.set_yticks([])
ax.set_frame_on(False)

png = OUT / "sheet.png"
fig.savefig(png, facecolor="white")
plt.close(fig)
print("CAD sheet saved", png, png.stat().st_size, "bytes")