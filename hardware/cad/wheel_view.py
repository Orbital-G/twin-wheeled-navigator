"""TPU 一体ホイールの詳細図 (外側から, 斜め外側, 斜め内側, 軸を通る断面)
使い方: python3 -I wheel_view.py ../out4_nospring
"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cadquery as cq, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import layout4 as LY, motor3506, mjrender
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
OUT = sys.argv[1]

def tri(s, tol=0.04):
    f = tempfile.mktemp(suffix=".stl"); cq.exporters.export(s, f, tolerance=tol, angularTolerance=0.15)
    m = trimesh.load(f); os.remove(f); return m

W = LY.WHEEL
wheel = tri(LY.wheel_tpu())
mot = {k: tri(s, 0.08) for k, s in motor3506.build().items() if k in ("stator", "rotor")}
C_W, C_M = "#5a5a64", "#b9bec4"
ctr = np.array([0, 0, 24.0])
cams = dict(
    face=(np.array([1, 0, 0]), np.array([0, 1, 0]), 92, ctr),                       # 外側 (+z) から真正面
    iso_out=(*mjrender.cam_axes((1, -1.2, 1.6), up=(0, 1, 0)), 100, ctr),
    iso_in=(*mjrender.cam_axes((1, -1.2, -1.3), up=(0, 1, 0)), 100, ctr),
)
img_w = mjrender.render([(wheel.vertices, wheel.faces, C_W)], cams, size=1600)
img_m = mjrender.render([(wheel.vertices, wheel.faces, C_W)] + [(m.vertices, m.faces, C_M) for m in mot.values()],
                        dict(iso_out=cams["iso_out"]), size=1600)

fig, axs = plt.subplots(2, 2, figsize=(14, 14))
def show(ax, im, ext, title):
    h = ext / 2; ax.imshow(im, extent=(-h, h, -h, h)); ax.set_xlim(-h, h); ax.set_ylim(-h, h); ax.axis("off"); ax.set_title(title, fontsize=13)
show(axs[0, 0], img_w["face"], 92, "外側から (ハブとスポークとリムの面はツライチ)")
show(axs[0, 1], img_m["iso_out"], 100, "斜め外側から (3506 に付けた状態, 灰色が 3506)")
show(axs[1, 0], img_w["iso_in"], 100, "斜め内側から (3506 のベルが入る逃げ r20.6)")

# 断面: x=0 の平面 (+y 側はスポークあり, -y 側はスポークの間)
ax = axs[1, 1]
T = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
def sec(mesh, col, hatch=None, ec="#222"):
    s = mesh.section(plane_origin=[0, 0, 0], plane_normal=[1, 0, 0])
    if s is None: return
    p2, _ = s.to_planar(to_2D=T, check=False)
    from shapely.geometry import Polygon as SP
    from functools import reduce
    loops = [SP(dl).buffer(0) for dl in p2.discrete if len(dl) > 3]
    shp = reduce(lambda a, b: a.symmetric_difference(b), loops)         # 偶奇規則で穴を作る
    for poly in getattr(shp, "geoms", [shp]):
        xs, ys = poly.exterior.xy
        ax.fill(xs, ys, facecolor=col, edgecolor=ec, lw=0.8, hatch=hatch)
        for it in poly.interiors:
            xi, yi = it.xy; ax.fill(xi, yi, facecolor="white", edgecolor=ec, lw=0.8)
for m in mot.values(): sec(m, "#dde1e5", ec="#888")
sec(wheel, "#6a6a74", hatch="////")
z1, f0 = W["z1"], W["face0"]
ax.axhline(z1, color="#1f4e8c", lw=0.8, ls=(0, (4, 3))); ax.text(43, z1 + 0.4, f"外側の面 z={z1:.0f} (ハブ, スポーク, リム, タイヤ側面がそろう)", color="#1f4e8c", fontsize=10, ha="right", va="bottom")
ax.axhline(f0, color="#888", lw=0.7, ls=(0, (2, 2)))
ax.annotate(f"3506 ベル端面 z={f0} (ハブはここに M2 x4 で座る)", xy=(-16, f0), xytext=(-44, 37.5), color="#555", fontsize=10,
            arrowprops=dict(arrowstyle="->", color="#777", lw=0.8))
ax.text(20, 9, "+y 側: スポークの断面", ha="center", fontsize=10); ax.text(-20, 9, "-y 側: スポークの間", ha="center", fontsize=10)
ax.set_xlim(-45, 45); ax.set_ylim(-4, 40); ax.set_aspect("equal"); ax.set_xlabel("半径方向 [mm]"); ax.set_ylabel("軸方向 z (3506 の座標) [mm]")
ax.set_title("軸を通る断面 (斜線が TPU, 灰色が 3506)", fontsize=13); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f"{OUT}/wheel_tpu.png", dpi=85)
print("wheel ok", "faces", len(wheel.faces), "vol cm3", round(wheel.volume / 1000, 2))
