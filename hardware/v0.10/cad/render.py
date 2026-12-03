import json, sys, numpy as np, trimesh
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
OUT = sys.argv[1]; D = json.load(open(f"{OUT}/model_data.json"))
def Ry(th):
    c, s = np.cos(th), np.sin(th); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
cols = dict(base="#9aa3ad", crank="#d4572a", coupler="#3b6fb6", rocker="#e0a020", wheel="#333333")
meshes = []
for link, fr in D["frames"].items():
    m = trimesh.load(f"{OUT}/meshes/{link}.stl")
    o = np.array(fr[:3]) * 1000; th = fr[3]
    # local = Ry(th)(p - o) -> p = Ry(th)^T local + o
    v = m.vertices @ Ry(th) + o
    meshes.append((link, trimesh.Trimesh(v, m.faces)))
full = trimesh.util.concatenate([m for _, m in meshes]); full.export(f"{OUT}/robot_ref_pose_mm.stl")
views = [("iso", 25, -60), ("side", 0, -90), ("front", 0, 0), ("top", 89, -90)]
fig = plt.figure(figsize=(16, 12))
for i, (nm, el, az) in enumerate(views):
    ax = fig.add_subplot(2, 2, i + 1, projection="3d")
    for link, m in meshes:
        f = m.faces
        if len(f) > 40000: f = f[::max(1, len(f) // 40000)]
        pc = Poly3DCollection(m.vertices[f], facecolor=cols[link.split("_")[0]], edgecolor="none", alpha=1.0)
        n = m.face_normals[np.isin(np.arange(len(m.faces)), np.arange(len(m.faces)))]
        ax.add_collection3d(pc)
    ax.set_xlim(-110, 140); ax.set_ylim(-125, 125); ax.set_zlim(-195, 55)
    ax.set_box_aspect((250, 250, 250)); ax.view_init(el, az); ax.set_title(nm)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
plt.tight_layout(); plt.savefig(f"{OUT}/render_ref_pose.png", dpi=80)
