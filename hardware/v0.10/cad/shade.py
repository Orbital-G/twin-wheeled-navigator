"""matplotlib で陰影付きの 3D 図を描く (三角形を 1 つのコレクションにまとめて奥行き順に描く)"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
L = np.array([0.35, -0.55, 0.75]); L /= np.linalg.norm(L)

def hex2rgb(c):
    return np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])

def draw(ax, items, lims, view, max_faces=60000, light=None):
    """items: [(trimesh, color_hex)], lims: ((x0,x1),(y0,y1),(z0,z1)), view: (elev, azim)"""
    lt = L if light is None else light
    polys, cols = [], []
    for m, c in items:
        if len(m.faces) == 0: continue
        f = m.faces; fn = m.face_normals
        if len(f) > max_faces:
            idx = np.linspace(0, len(f) - 1, max_faces).astype(int); f = f[idx]; fn = fn[idx]
        sh = 0.35 + 0.65 * np.abs(fn @ lt)
        polys.append(m.vertices[f]); cols.append(np.clip(hex2rgb(c)[None] * sh[:, None] + 0.06, 0, 1))
    fc = np.concatenate(cols)
    ax.add_collection3d(Poly3DCollection(np.concatenate(polys), facecolors=fc, edgecolors=fc, linewidths=0.2))
    (x0, x1), (y0, y1), (z0, z1) = lims
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0)); ax.view_init(*view); ax.set_axis_off()

def crop(path, margin=20):
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB"); bg = Image.new("RGB", im.size, (255, 255, 255))
    bb = ImageChops.difference(im, bg).getbbox()
    im.crop((max(bb[0] - margin, 0), max(bb[1] - margin, 0), min(bb[2] + margin, im.width), min(bb[3] + margin, im.height))).save(path)
