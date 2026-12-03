"""v0.10: スイッチの付け方の図 (後壁の押しボタン 2 つ, 蓋の緊急停止)
使い方: python3 switch_fig.py ../out10_nospring
出力: <OUT>/views/switch_mount.png
"""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, trimesh
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mjrender, palette, elec
from ver import VERSION
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
OUT = sys.argv[1]
D = json.load(open(f"{OUT}/model_data.json"))
names = [nm for link, nm, mat, g in D["report"] if link == "base"]
M = {nm: trimesh.load(f"{OUT}/parts_stl/{nm}.stl") for nm in names}
COL = palette.ELEC | dict(body_box="#c9d0d6", body_lid="#dde2e6", act_shell="#9aa3ad", act_motor="#4d555e", act_="#5b8fd1")
def color(nm):
    for k, v in COL.items():
        if nm.startswith(k): return v
    return "#999999"

E, R = elec.ESTOP, elec.REAR_BTN
blo, bhi = M["body_box"].bounds
BLUE = "#1f4e8c"; RED = "#c0392b"


def dim(ax, p0, p1, off, text, horiz=True, fs=9.5):
    k = dict(color=BLUE, lw=0.8)
    if horiz:
        ax.plot([p0[0], p0[0]], [p0[1], off], **k, ls=(0, (2, 2))); ax.plot([p1[0], p1[0]], [p1[1], off], **k, ls=(0, (2, 2)))
        ax.annotate("", (p0[0], off), (p1[0], off), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=0.8, shrinkA=0, shrinkB=0))
        ax.text((p0[0] + p1[0]) / 2, off + 1.2, text, ha="center", va="bottom", color=BLUE, fontsize=fs)
    else:
        ax.plot([p0[0], off], [p0[1], p0[1]], **k, ls=(0, (2, 2))); ax.plot([p1[0], off], [p1[1], p1[1]], **k, ls=(0, (2, 2)))
        ax.annotate("", (off, p0[1]), (off, p1[1]), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=0.8, shrinkA=0, shrinkB=0))
        ax.text(off - 1.2, (p0[1] + p1[1]) / 2, text, ha="right", va="center", rotation=90, color=BLUE, fontsize=fs)


def note(ax, p, t, xy, fs=9.5, c="#222"):
    ax.annotate(t, p, xy, fontsize=fs, color=c, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#555", lw=0.7, shrinkA=0, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


# ---------------- 1, 2: 後ろから と 上から (描画) ----------------
show = ["body_box", "body_lid", "SW_power_button", "SW_cal_button", "ESTOP_head"]
items = [(M[n].vertices, M[n].faces, color(n)) for n in show]
c_rear = np.array([blo[0], 0.0, 0.0]); c_top = np.array([(blo[0] + bhi[0]) / 2, 0.0, 60.0])
CAMS = dict(rear=(np.array([0, -1, 0]), np.array([0, 0, 1]), 150.0, c_rear),
            top=(np.array([0, -1, 0]), np.array([1, 0, 0]), 230.0, c_top))
imgs = mjrender.render(items, CAMS, size=2000)
def P(p, v):
    ex, ey, _, c = CAMS[v]; p = np.asarray(p, float) - c; return np.array([p @ ex, p @ ey])

fig = plt.figure(figsize=(22, 15))
gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.2], hspace=0.12, wspace=0.10)

ax = fig.add_subplot(gs[0, 0]); h = CAMS["rear"][2] / 2
ax.imshow(imgs["rear"], extent=(-h, h, -h, h), interpolation="lanczos")
ya, yb = [y for y, _ in R["ys"]]
pa, pb = P([blo[0], ya, R["z"]], "rear"), P([blo[0], yb, R["z"]], "rear")
pf = P([blo[0], 0, blo[2]], "rear")
dim(ax, pa, pb, pa[1] + 16, f"{abs(ya - yb):.0f}")
dim(ax, (pb[0], pf[1]), pb, pb[0] + 14, f"床から {R['z'] - blo[2]:.0f}", horiz=False)
note(ax, pa, "電源 (J12)\n短く押すと入, 入っている時に\n短く押すとシャットダウン,\n5 秒押し続けると強制的に切れる", (-128, pa[1] + 22))
note(ax, pb, "キャリブレーション (J13)\n押すと GPIO5 が 0", (62, pb[1] + 18))
pe = P([E["x"], E["y"], blo[2]], "rear"); pe[1] = P([0, 0, 70], "rear")[1]
note(ax, pe, "緊急停止 (蓋の上)", (-128, pe[1] - 14), c=RED)
ax.set_xlim(-130, 130); ax.set_ylim(-72, 72); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("後ろから。押しボタン E-Switch PS1024ABLK x2 (穴 φ7.2, 図は印刷の縮みを見て φ7.4)\n"
             f"まわりのガード (外径 {R['guard_out']:.0f}, 内径 {R['guard_in']:.0f}, 高さ {R['guard_h']:.0f}) は箱と一体。後ろへ転んでも押されにくい",
             fontsize=11.5, loc="left")

ax = fig.add_subplot(gs[0, 1]); h = CAMS["top"][2] / 2
ax.imshow(imgs["top"], extent=(-h, h, -h, h), interpolation="lanczos")
pe = P([E["x"], E["y"], 60], "top"); pfr = P([bhi[0], E["y"], 60], "top"); psd = P([E["x"], bhi[1], 60], "top")
dim(ax, pe, (pe[0], pfr[1]), pe[0] - 34, f"前の面から {bhi[0] - E['x']:.0f}", horiz=False)
dim(ax, (psd[0], pfr[1]), (pe[0], pfr[1]), pfr[1] + 8, f"左の面から {bhi[1] - E['y']:.0f}")
note(ax, pe, f"緊急停止 (手持ち, ねじ φ15.6)\n蓋の穴 φ{E['hole_d']:.1f} (φ16.2 相当)\n頭と胴は仮の形", (pe[0] + 72, pe[1] - 40), c=RED)
pb_ = P([elec.BATT["x"][0], elec.BATT["y"][1], 60], "top"); pb2 = P([elec.BATT["x"][1], elec.BATT["y"][0], 60], "top")
ax.add_patch(plt.Rectangle((min(pb_[0], pb2[0]), min(pb_[1], pb2[1])), abs(pb2[0] - pb_[0]), abs(pb2[1] - pb_[1]), fill=False, ec="#b07a10",
                           lw=1.3, ls=(0, (5, 3))))
ax.text((pb_[0] + pb2[0]) / 2, (pb_[1] + pb2[1]) / 2, "バッテリ\n(蓋の下)", ha="center", va="center", fontsize=9, color="#b07a10")
pfF = P([bhi[0], 0, 60], "top")
ax.annotate("前", (pfF[0] + 40, pfF[1] + 4), (pfF[0] + 40, pfF[1] + 16), ha="center", va="bottom", color=BLUE, fontsize=11,
            arrowprops=dict(arrowstyle="<-", color=BLUE, lw=1.0))
ax.set_xlim(-100, 100); ax.set_ylim(-108, 126); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("上から (上が前)。緊急停止は蓋の左前, バッテリの横の空き (蓋を外すと一緒に持ち上がる)", fontsize=11.5, loc="left")


# ---------------- 3, 4: 断面 ----------------
def section(mesh, origin, normal, axes):
    seg = trimesh.intersections.mesh_plane(mesh, normal, origin)
    if len(seg) == 0: return None
    seg2 = np.stack([seg @ axes[0], seg @ axes[1]], -1).round(4)
    polys = list(polygonize([LineString(s) for s in seg2]))
    if not polys: return None
    g = polys[0]
    for p in polys[1:]: g = g.symmetric_difference(p)
    return g


def draw(ax, g, c, alpha=1.0, z=1):
    for p in getattr(g, "geoms", [g]):
        if not isinstance(p, Polygon) or p.area < 0.05: continue
        x, y = p.exterior.xy; ax.fill(x, y, fc=c, ec="#333", lw=0.6, alpha=alpha, zorder=z)
        for r in p.interiors:
            x, y = r.xy; ax.fill(x, y, fc="white", ec="#333", lw=0.6, zorder=z + 0.1)


ax = fig.add_subplot(gs[1, 0])
sec = ["body_box", "body_lid", "ESTOP_body", "ESTOP_head", "battery_4S", "FP_board", "Pi_shelf", "RPi4_board", "cable_USB_MKS0"]
for n in sec:
    g = section(M[n], [E["x"], 0, 0], [1, 0, 0], (np.array([0, 1, 0]), np.array([0, 0, 1])))
    if g is not None: draw(ax, g, color(n), 0.95 if n.startswith(("body", "ESTOP")) else 0.6)
zr = E["z_lid"] - E["ring_t"]; zt = E["z_lid"] + E["lid_t"]
dim(ax, (E["y"] + E["ring_r"], zr), (E["y"] + E["ring_r"], zt), E["y"] + E["ring_r"] + 10, f"板厚 {zt - zr:.1f}", horiz=False, fs=9)
dim(ax, (E["y"] - E["body_d"] / 2, zr), (E["y"] - E["body_d"] / 2, E["z_bottom"]), E["y"] - E["body_d"] / 2 - 4,
    f"蓋の下に使える長さ {zr - E['z_bottom']:.1f}", horiz=False, fs=9)
note(ax, (E["y"] + 8, zt + 14), "頭 (押す所)。ひねると戻る形が多い", (E["y"] + 20, zt + 26))
note(ax, (E["y"] + E["nut_d"] / 2 - 1, zr - 2), "付属のプラスチックのナットで\n蓋と輪をはさんで締める", (E["y"] + 26, zr - 14))
note(ax, (E["y"] + E["ring_r"] - 2, zr + 0.7), f"蓋の下側の輪\n(厚み {E['ring_t']}, 半径 {E['ring_r']:.0f}, 蓋と一体)", (E["y"] + 30, zr + 9))
note(ax, (E["y"] + 6, (E["z_bottom"] + zr) / 2), "接点ブロック (NC を使う)\n線は J14 へ\n(蓋を横に置ける長さ 250 mm)", (E["y"] + 26, 24))
note(ax, (8.0, elec.BATT["z"][1] - 4), "バッテリの上面", (-26, 6))
ax.set_xlim(-30, 100); ax.set_ylim(0, 86); ax.set_aspect("equal"); ax.grid(alpha=0.2)
ax.set_xlabel("y (左が +)  mm"); ax.set_ylabel("z  mm")
ax.set_title(f"緊急停止の断面 (x = {E['x']:.0f}, 前から見た)。穴 φ{E['hole_d']}, 胴は仮に φ{E['body_d']:.0f}", fontsize=11.5, loc="left")

ax = fig.add_subplot(gs[1, 1])
y0 = R["ys"][0][0]
sec = ["body_box", "SW_power_button", "act_shell_back_cup_L", "act_motor5010_rotor_L", "MKS_ESP32_FOC_0", "MKS_ESP32_FOC_1", "PWR_IO_board",
       "IB_J12_PH2", "IB_J13_PH2"]
for n in sec:
    if n not in M: continue
    g = section(M[n], [0, y0, 0], [0, 1, 0], (np.array([1, 0, 0]), np.array([0, 0, 1])))
    if g is not None: draw(ax, g, color(n), 0.95 if n.startswith(("body", "SW")) else 0.6)
xo, xi = elec.X_REAR_OUT, elec.X_REAR_IN
note(ax, (xo - R["cap_h"] + 1, R["z"] - 2), "押し棒 φ6\n(外へ約 8.6)", (-117, -27))
note(ax, (xo - R["guard_h"] + 1, R["z"] + R["guard_out"] / 2 - 1), "ガード\n(箱と一体)", (-117, -9))
note(ax, (xi + R["body_L"] - 2, R["z"]), "胴とはんだ端子 (約 φ10 x 21, 目安)\nM7 のナットで後壁 (2.5) をはさむ\n線は PH 2P で J12, J13 へ", (xi + 30, R["z"] - 10))
note(ax, (-55, -30), "アクチュエータ (左) の下の空き\n(線の通り道)", (-30, -2))
dim(ax, (xo - R["guard_h"], blo[2]), (xo - R["guard_h"], R["z"]), xo - R["guard_h"] - 4, f"床から {R['z'] - blo[2]:.0f}", horiz=False, fs=9)
ax.set_xlim(-118, 20); ax.set_ylim(-68, 10); ax.set_aspect("equal"); ax.grid(alpha=0.2)
ax.set_xlabel("x (右が前)  mm"); ax.set_ylabel("z  mm")
ax.set_title(f"電源ボタンの断面 (y = +{y0:.0f}, 右が前)。キャリブのボタンは y = -{y0:.0f} で同じ形", fontsize=11.5, loc="left")

fig.suptitle(f"Twin-Wheeled Robot {VERSION}  スイッチの付け方 (後壁に押しボタン 2 つ, 蓋に緊急停止)  寸法 mm, 胴体座標 (x 前, y 左, z 上)",
             fontsize=16, x=0.01, ha="left")
os.makedirs(f"{OUT}/views", exist_ok=True)
fig.savefig(f"{OUT}/views/switch_mount.png", dpi=90, bbox_inches="tight", pad_inches=0.3)
print("saved switch_mount")
