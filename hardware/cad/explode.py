"""減速機ユニットの分解図: 分解 STEP, 3D 陰影図, 分解断面図"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import sys, os, tempfile, numpy as np, cadquery as cq, trimesh
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Polygon as MP
import actuator as ACT, gears as G
import layout4  # 出力ハブの延長, スタブ長, フランジ無しをここで決める
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "IPAexGothic", "DejaVu Sans"]
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
gp = G.make_all(ring_od=ACT.P["shell_od"]); parts, info = ACT.build(gp)
D = {n: (s, m) for n, s, m in parts}
zt = info["z_stub_tip"]
D["AS5048_board"] = (cq.Workplane("XY").box(25, 25, 1.6).translate((0, 0, zt + 2.3 + 0.8))
                     .union(cq.Workplane("XY").box(5, 6.4, 1.0).translate((0, 0, zt + 1.8))), "pcb")
# (表示名, 部品キー群, 分解オフセット, 色)
groups = [
    ("1 シェル後ろカップ", ["shell_back_cup"], -75, "#9aa3ad"),
    ("2 BLDC5010 (支給STEP)", ["motor5010_stator", "motor5010_rotor"], -38, "#5d6670"),
    ("3 ロータアダプタ (M3皿 x4)", ["sun_adapter"], 0, "#e07b39"),
    ("4 太陽ギア 12T", ["sun_12T"], 16, "#d4572a"),
    ("5 キャリア下板 (柱3本)", ["carrier_lower"], 34, "#5b8fd1"),
    ("6 遊星ギア 18T x3 + 683ZZ x6", [f"planet_18T_{k}" for k in range(3)], 54, "#3b6fb6"),
    ("7 遊星ピン φ3 x3", [f"planet_pin_{k}" for k in range(3)], 72, "#222222"),
    ("8 キャリア上板 + 出力ハブ (フランジ無し)", ["carrier_upper_output"], 92, "#2e5a96"),
    ("8a M3 インサート x4 (ハブの端面, クランク用 ⑥)", ["ins_M3_hub"], 100, "#c8a040"),
    ("9 出力軸受 6706ZZ", [n for n in D if n.startswith("bearing_")], 112, "#444444"),
    ("10a M3 インサート x4 (後ろカップからの M3 を受ける ⑤)", ["ins_M3_joint"], 149, "#c8a040"),
    ("10 リングキャップ (内歯48T)", ["shell_ring_cap"], 159, "#b7bec6"),
    ("10b M3 インサート x4 (箱の外からの M3x8 を受ける ①)", ["ins_M3_flange"], 169, "#c8a040"),
    ("11 出力スタブ軸 φ8 (クランクはハブ端面に M3 x4)", ["output_stub"], 163, "#7fb3d5"),
    ("12 磁石 φ6x2.5", ["magnet_6x2.5"], 171, "#c0392b"),
    ("13 AS5048 (外側プレートのカバーに固定)", ["AS5048_board"], 181, "#2e8b57"),
]

# ---- 分解 STEP ----
asm = cq.Assembly(name="actuator_exploded")
for label, keys, dz, col in groups:
    for k in keys:
        s = D[k][0]
        asm.add(s.translate((0, 0, dz)), name=k, color=cq.Color(*[int(col[i:i+2], 16) / 255 for i in (1, 3, 5)], 1))
asm.save(f"{OUT}/actuator_exploded.step")

def tri(s, tol=0.08):
    f = tempfile.mktemp(suffix=".stl")
    try:
        cq.exporters.export(s, f, tolerance=tol, angularTolerance=0.3)
        m = trimesh.load(f); os.remove(f); return m
    except Exception:
        return trimesh.Trimesh()

# ---- 3D 陰影図 (全体 + 1/4 カット) ----
L = np.array([0.4, -0.6, 0.7]); L /= np.linalg.norm(L)
def shaded(ax, cut):
    polys, cols = [], []
    for label, keys, dz, col in groups:
        for k in keys:
            s = D[k][0]
            if cut:
                s = s.cut(cq.Workplane("XY").box(200, 200, 400, centered=(False, False, True)).translate((0, -200, 0)))
            m = tri(s.translate((0, 0, dz)))
            if len(m.faces) == 0: continue
            sh = 0.38 + 0.62 * np.clip(m.face_normals @ L, 0, 1)
            base = np.array([int(col[i:i+2], 16) / 255 for i in (1, 3, 5)])
            polys.append(m.vertices[m.faces]); cols.append(np.clip(base[None, :] * sh[:, None] + 0.08, 0, 1))
    fc = np.concatenate(cols)
    pc = Poly3DCollection(np.concatenate(polys), facecolors=fc, edgecolors=fc, linewidths=0.3)
    ax.add_collection3d(pc)
    ax.set_xlim(-45, 45); ax.set_ylim(-45, 45); ax.set_zlim(-80, 290); ax.set_box_aspect((90, 90, 370))
    ax.view_init(18, -55); ax.set_axis_off()
fig = plt.figure(figsize=(14, 17))
for i, (cut, ttl) in enumerate([(False, "分解図"), (True, "分解図 (1/4カット)")]):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d"); shaded(ax, cut); ax.set_title(ttl, fontsize=15)
    if i == 1:
        for label, keys, dz, col in groups:
            zc = np.mean([D[k][0].val().BoundingBox().center.z for k in keys]) + dz
            ax.text(40, 40, zc, "  " + label, fontsize=11, color="k")
plt.subplots_adjust(left=-0.08, right=0.92, top=0.96, bottom=0.0, wspace=-0.35)
plt.savefig(f"{OUT}/actuator_exploded_3d.png", dpi=85)
from PIL import Image, ImageChops
_im = Image.open(f"{OUT}/actuator_exploded_3d.png").convert("RGB")
_b = ImageChops.difference(_im, Image.new("RGB", _im.size, (255, 255, 255))).getbbox()
_im.crop((max(_b[0] - 30, 0), max(_b[1] - 30, 0), min(_b[2] + 30, _im.width), min(_b[3] + 30, _im.height))).save(f"{OUT}/actuator_exploded_3d.png")

# ---- 分解断面図 (x=0 断面) ----
fig, ax = plt.subplots(figsize=(10, 15))
for label, keys, dz, col in groups:
    for k in keys:
        m = tri(D[k][0], 0.03)
        sec = m.section(plane_origin=(0, 0, 0), plane_normal=(1, 0, 0))
        if sec is None: continue
        for pts in sec.discrete:
            xy = pts[:, [1, 2]].copy(); xy[:, 1] += dz
            ax.add_patch(MP(xy, closed=True, fc=col, ec="k", lw=0.4, alpha=0.9))
    zc = np.mean([D[k][0].val().BoundingBox().center.z for k in keys]) + dz
    ax.annotate(label, xy=(36, zc), xytext=(45, zc), fontsize=10, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="gray"))
ax.set_aspect("equal"); ax.set_xlim(-40, 115); ax.set_ylim(-82, 290)
ax.set_xlabel("y [mm]"); ax.set_ylabel("軸方向 (分解オフセット込み)"); ax.grid(alpha=0.2)
ax.set_title("減速機ユニット 分解断面 (x=0 面, 遊星1個を通る)")
plt.savefig(f"{OUT}/actuator_exploded_section.png", dpi=90, bbox_inches="tight")
print("ok")
