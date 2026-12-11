import numpy as np
import matplotlib

matplotlib.use("Agg")

from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image


def save_solid(path, verts, faces, face_normals, elev=22.0, azim=-52.0,
               base=(0.16, 0.30, 0.55), dpi=150, figsize=(4.6, 4.6), pad=1.18):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    shaded(ax, verts, faces, face_normals, camera_dir(elev, azim), base)
    ax.view_init(elev=elev, azim=azim)
    autosquare(ax, verts, pad=pad)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path


def simplify_polyline(pts, tol):
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 3 or tol <= 0:
        return pts
    stack = [(0, len(pts) - 1)]
    keep = {0, len(pts) - 1}
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = pts[j] - pts[i]
        l2 = seg @ seg
        if l2 == 0:
            continue
        t = np.clip(((pts[i + 1:j] - pts[i]) @ seg) / l2, 0.0, 1.0)
        proj = pts[i:i + 1] + t[:, None] * seg[None, :]
        d = np.linalg.norm(pts[i + 1:j] - proj, axis=1)
        m = int(np.argmax(d))
        if d[m] > tol:
            keep.add(i + 1 + m)
            stack.append((i, i + 1 + m))
            stack.append((i + 1 + m, j))
    return pts[sorted(keep)]


def walk_edges(edges):
    from collections import defaultdict

    adj = defaultdict(list)
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    out = []
    while any(adj.values()):
        start = next(v for v in adj if adj[v])
        cyc = []
        cur = start
        prev = None
        closed = False
        while True:
            cyc.append(cur)
            if prev is not None:
                adj[prev].remove(cur)
                adj[cur].remove(prev)
                if not adj[prev]:
                    del adj[prev]
                if not adj[cur]:
                    del adj[cur]
            nbrs = adj.get(cur)
            if not nbrs:
                break
            nxt = nbrs[0]
            prev, cur = cur, nxt
            if cur == start:
                closed = True
                break
        out.append((np.array(cyc, dtype=int), closed))
    return out


def trace_loops(edges):
    return [p for p, c in walk_edges(edges) if c]


def trace_chains(edges):
    return [p for p, c in walk_edges(edges) if not c]


def trace_all(edges):
    return [p for p, _c in walk_edges(edges)]


def alpha_shell(pts, alpha):
    from scipy.spatial import Delaunay

    pts = np.asarray(pts, dtype=float)
    if len(pts) < 4:
        return []
    tri = Delaunay(pts)
    A = pts[tri.simplices]
    a = np.linalg.norm(A[:, 1] - A[:, 0], axis=1)
    b = np.linalg.norm(A[:, 2] - A[:, 0], axis=1)
    c = np.linalg.norm(A[:, 2] - A[:, 1], axis=1)
    s = (a + b + c) / 2.0
    area = np.sqrt(np.clip(s * (s - a) * (s - b) * (s - c), 0.0, None))
    R = (a * b * c) / (4.0 * area + 1e-12)
    simp = tri.simplices[R < alpha]
    if len(simp) == 0:
        return []
    edges = np.sort(
        np.vstack([simp[:, [0, 1]], simp[:, [1, 2]], simp[:, [2, 0]]]), axis=1
    )
    u, cnt = np.unique(edges, axis=0, return_counts=True)
    be = u[cnt == 1]
    return [pts[path] for path in trace_loops(be)]


def camera_dir(elev, azim):
    e = np.deg2rad(elev)
    a = np.deg2rad(azim)
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def face_shade(normals, light_dir):
    L = np.asarray(light_dir, dtype=float)
    L = L / (np.linalg.norm(L) + 1e-12)
    lam = np.clip(normals @ L, 0.0, 1.0)
    return 0.32 + 0.68 * lam


def shaded(axis, verts, faces, face_normals, view_dir, base_color, alpha=1.0, edge_alpha=0.0):
    l = face_shade(face_normals, view_dir)
    rgb = np.asarray(base_color, dtype=float)
    fc = np.clip(rgb[None, :] * l[:, None], 0.0, 1.0)
    fc = np.hstack([fc, np.full((len(fc), 1), alpha)])
    coll = Poly3DCollection(
        verts[faces],
        facecolors=fc,
        edgecolors=(0, 0, 0, edge_alpha),
        linewidths=0.4,
    )
    axis.add_collection3d(coll)


def autosquare(axis, verts, pad=1.18):
    r = max(1e-9, float(np.linalg.norm(verts, axis=1).max()))
    axis.set_box_aspect((1, 1, 1))
    axis.set_xlim(-pad * r, pad * r)
    axis.set_ylim(-pad * r, pad * r)
    axis.set_zlim(-pad * r, pad * r)
    axis.set_axis_off()
    return r


def canvas_size(axis):
    fig = axis.figure
    fig.canvas.draw()
    return np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(
        fig.canvas.get_width_height()[::-1] + (3,)
    ).copy()


def save_gif(frames, path, duration_ms=55):
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(
        path,
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=0,
    )
    return path