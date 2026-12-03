"""電装の固定の説明図 (v0.9)
1) mounting_exploded.png: 床の支柱から Pi 4 までを上下に分解した 3D 陰影図 (インサート, スペーサのオス, ねじも形に入れる)。
   箱と一体の部分 (床の支柱, 側壁の受け) は灰色。側壁は受けの周りだけ切り出して, 受けに載る部品と同じ段に置く
2) mounting_section.png: 前から見た略図 (寸法は実寸) で, どこが箱に留まっているかを示す
使い方: python3 mount_fig.py <出力フォルダ>
"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cadquery as cq, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
from matplotlib.patches import Rectangle, Polygon
import elec, palette

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)

P = {n: s for n, s, m in elec.parts_R()}
H = elec.mks_hole_xy()
ZF = -61.5                                   # 箱の床の上面
YW = elec.Y_WALL                             # 側壁の内面 |y|
BRASS, STEEL, PRINT, BOX = "#c8a040", "#5b6168", "#e07a2a", "#b9bec4"


def cyl(x, y, r, z0, z1):
    return cq.Workplane("XY").circle(r).extrude(z1 - z0).translate((x, y, z0))


def screw(x, y, z_head_bottom, L):
    """M2.5 なべねじ (頭 φ4.5 x 1.7, 軸 L)"""
    return cyl(x, y, 2.25, z_head_bottom, z_head_bottom + 1.7).union(cyl(x, y, 1.25, z_head_bottom - L, z_head_bottom))


def male(x, y, z_bottom_of_hex, L=6.0):
    return cyl(x, y, 1.25, z_bottom_of_hex - L, z_bottom_of_hex)


def col_of(n):
    return next((v for k, v in palette.ELEC.items() if n.startswith(k)), "#9aa0a6")


def wall_piece(nm):
    """側壁の受けと, その周りの側壁 (外面 |y| 55 まで) を切り出す"""
    out = []
    for (n, xa, xb, zt, dep, sy, sg) in elec.corbels():
        if n != nm: continue
        c = elec.corbel_solid(xa, xb, zt, dep, sy, sg)
        ya, yb = sorted([sg * YW, sg * (YW + 2.5)])
        w = cq.Workplane("XY").box(xb - xa + 8, yb - ya, dep + 12).translate(((xa + xb) / 2, (ya + yb) / 2, zt - (dep + 12) / 2 + 4))
        out.append((w.union(c), BOX))
    return out


def ins(prefix):
    return [(P[n], BRASS) for n in P if n.startswith(prefix)]


# 床と支柱 (箱と一体)
floor = cq.Workplane("XY").box(90, 70, 2.5).translate((elec.STACK_C[0], 0, ZF - 1.25))
for (x, y) in H:
    floor = floor.union(cyl(x, y, 3.0, ZF, elec.Z_MKS0)).cut(cyl(x, y, 1.6, ZF + 1.0, elec.Z_MKS0 + 1))

zib = elec.Z_PWR + elec.PCB_T                     # 統合基板の上面 = 押さえの下面 = 受けの上面
hy = abs(H[0][1]); IBB = elec.IBB
zs = elec.Z_SHELF + elec.SHELF_T
sh_xy = [((xa + xb) / 2, sg * sy) for (n, xa, xb, zt, dep, sy, sg) in elec.corbels() if n == "shelf"]
G = [  # (表示名, [(形, 色)], 分解の段)
    ("箱の床と支柱 x4 (箱と一体の 3D プリント)", [(floor, BOX)], 0),
    ("M2.5 インサート x4 (床の支柱に圧入)", ins("ins_M25_post"), 1),
    ("MKS 下段 (右脚)", [(P[n], col_of(n)) for n in P if n.startswith("conn_") and n.endswith("MKS0") or n == "MKS_ESP32_FOC_0"], 2),
    ("M2.5 x 20 スペーサ x4 (オスメス, オスを支柱のインサートへ)",
     [(P[f"standoff_M25x20_0{j}"].union(male(x, y, elec.Z_MKS0 + elec.PCB_T)), BRASS) for j, (x, y) in enumerate(H)], 3),
    ("MKS 中段 (左脚)", [(P[n], col_of(n)) for n in P if n.startswith("conn_") and n.endswith("MKS1") or n == "MKS_ESP32_FOC_1"], 4),
    ("M2.5 x 20 スペーサ x4 (オスメス)",
     [(P[f"standoff_M25x20_1{j}"].union(male(x, y, elec.Z_MKS1 + elec.PCB_T)), BRASS) for j, (x, y) in enumerate(H)], 5),
    ("統合基板 v0.6 (上の 4 隅にスペーサのめねじが来る)", [(P[n], col_of(n)) for n in P if n == "PWR_IO_board" or n.startswith("IB_") and not n.startswith("IB_bracket")], 6),
    ("側壁の受け x4 + M2.5 インサート x4 (箱と一体。上面は統合基板の上面と同じ高さ)", wall_piece("ib") + ins("ins_M25_ib_corbel"), 6),
    ("統合基板の押さえ x4 (3D プリント, 幅 6 x 厚さ 4)", [(P[n], PRINT) for n in P if n.startswith("IB_bracket")], 7),
    ("M2.5 x 10 ねじ x4 (押さえ → 統合基板 → スペーサ)\nM2.5 x 8 ねじ x4 (押さえ → 受けのインサート)",
     [(screw(x, sg * hy, zib + IBB["t"], 10.0), STEEL) for x, sg in elec.ib_bracket_xy()]
     + [(screw(x, sg * IBB["screw_y"], zib + IBB["t"], 8.0), STEEL) for x, sg in elec.ib_bracket_xy()], 8),
    ("側壁の受け x4 + M2.5 インサート x4 (箱と一体, 棚用)", wall_piece("shelf") + ins("ins_M25_shelf_corbel"), 9),
    ("Pi 4 の棚 (3D プリント) + M2.5 インサート x4 (ボスに圧入)", [(P["Pi_shelf"], PRINT)] + ins("ins_M25_shelf_") , 10),
    ("M2.5 x 6 ねじ x4 (棚 → 受けのインサート)", [(screw(x, y, zs, 6.0), STEEL) for x, y in sh_xy], 11),
    ("Raspberry Pi 4 (+ ヒートシンク)", [(P[n], col_of(n)) for n in ("RPi4_board", "RPi4_GPIO_socket", "RPi4_heatsink")], 12),
    ("M2.5 x 5 ねじ x4 (Pi 4 → 棚のインサート)", [(screw(x, y, elec.Z_PI + elec.PI_T, 5.0), STEEL) for x, y in elec.pi_xy()], 13),
]
# 棚のインサートの接頭辞 "ins_M25_shelf_" は受けのインサート "ins_M25_shelf_corbel" も拾うので外す
G[11] = (G[11][0], [(s, c) for s, c in G[11][1] if not any(s is P[n] for n in P if n.startswith("ins_M25_shelf_corbel"))], G[11][2])
GAP = 19.0
KMAX = max(k for _, _, k in G)


def tri(s, tol=0.1):
    f = tempfile.mktemp(suffix=".stl")
    cq.exporters.export(s, f, tolerance=tol, angularTolerance=0.3)
    m = trimesh.load(f); os.remove(f); return m


# ---------------- 1) 分解図 ----------------
L = np.array([0.35, -0.55, 0.75]); L /= np.linalg.norm(L)
polys, cols, anchors = [], [], []
for lab, items, k in G:
    dz = k * GAP; lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for s, c in items:
        m = tri(s); m.apply_translation((0, 0, dz))
        sh = 0.40 + 0.60 * np.clip(m.face_normals @ L, 0, 1)
        base = np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])
        polys.append(m.vertices[m.faces]); cols.append(np.clip(base[None, :] * sh[:, None] + 0.06, 0, 1))
        lo = np.minimum(lo, m.bounds[0]); hi = np.maximum(hi, m.bounds[1])
    anchors.append(np.array([hi[0], lo[1], (lo[2] + hi[2]) / 2]))     # 右手前の角の高さの中ほど
fig = plt.figure(figsize=(17, 19))
ax = fig.add_subplot(111, projection="3d")
fc = np.concatenate(cols)
ax.add_collection3d(Poly3DCollection(np.concatenate(polys), facecolors=fc, edgecolors=fc, linewidths=0.25))
cx = elec.STACK_C[0]
ztop = 55 + KMAX * GAP
ax.set_xlim(cx - 62, cx + 62); ax.set_ylim(-62, 62); ax.set_zlim(-70, ztop)
ax.set_box_aspect((124, 124, ztop + 70)); ax.view_init(16, -62); ax.set_axis_off()
fig.text(0.03, 0.975, "電装の固定 (v0.9): 統合基板は押さえ 4 本で, Pi 4 は棚ごと, どちらも側壁の受けに留める\n"
         "灰色 = 箱と一体 (床の支柱, 側壁の受け。側壁は受けの周りだけ切り出して, 受けに載る部品の段に置く)", fontsize=14.5, va="top")
plt.subplots_adjust(left=-0.20, right=0.68, top=0.95, bottom=0.0)
fig.canvas.draw()
inv = fig.transFigure.inverted()
pts = []
for (lab, items, k), a in zip(G, anchors):
    x2, y2, _ = proj3d.proj_transform(*a, ax.get_proj())
    pts.append(inv.transform(ax.transData.transform((x2, y2))))
# ラベルの縦位置: 番号の順に下から並べ, 重ならないように送る
ys = [p[1] for p in pts]; order = range(len(G)); ylab = list(ys); last = -1
for i in order:
    nl = G[i][0].count("\n") + 1
    y = max(ys[i], last + 0.012 + 0.0085 * (nl - 1)) if last > 0 else ys[i]
    ylab[i] = y; last = y + 0.0085 * (nl - 1)
for i, ((lab, items, k), p) in enumerate(zip(G, pts)):
    fig.text(0.585, ylab[i], f"{i + 1:>2}  " + lab.replace("\n", "\n      "), fontsize=11.5, color="#1d2a38", va="center")
    fig.add_artist(plt.Line2D([p[0] + 0.005, 0.56, 0.58], [p[1], ylab[i], ylab[i]], transform=fig.transFigure, color="#9aa0a6", lw=0.7))
fig.text(0.585, 0.06, "組む順: 番号の順。8 と 11 の受けは箱と一体 (図では分解のために持ち上げている)。\n"
         "8 の上面は 7 の統合基板の上面と同じ高さ。11 の上面に 12 の棚が載る。\n"
         "インサートは先に圧入しておく (床の支柱, 受け, 棚のボス)。", fontsize=11, color="#555", va="top")
fig.savefig(f"{OUT}/mounting_exploded.png", dpi=85, facecolor="w")
plt.close(fig)
from PIL import Image, ImageChops
_im = Image.open(f"{OUT}/mounting_exploded.png").convert("RGB")
_b = ImageChops.difference(_im, Image.new("RGB", _im.size, (255, 255, 255))).getbbox()
_im.crop((max(_b[0] - 30, 0), max(_b[1] - 30, 0), min(_b[2] + 30, _im.width), min(_b[3] + 30, _im.height))).save(f"{OUT}/mounting_exploded.png")

# ---------------- 2) 前から見た略図 (y-z, 寸法は実寸) ----------------
WI, ZT = YW, 51.5           # 箱の内側 (y), 蓋の下面
fig, ax = plt.subplots(figsize=(11, 9.4))
gray, dark, hot = "#c9ced3", "#7d858d", "#8e96a0"
for r in ((-55, ZF - 2.5, 110, 2.5), (-55, ZF - 2.5, 2.5, ZT - ZF + 5), (52.5, ZF - 2.5, 2.5, ZT - ZF + 5), (-55, ZT, 110, 2.5)):
    ax.add_patch(Rectangle(r[:2], r[2], r[3], fc=gray, ec=dark, lw=0.8))
ax.text(0, ZT + 4.5, "蓋", ha="center", fontsize=9.5, color=dark)
for y in (-hy, hy):                                   # 床の支柱
    ax.add_patch(Rectangle((y - 3, ZF), 6, elec.Z_MKS0 - ZF, fc=hot, ec=hot))
def board(z, lab, c):
    ax.add_patch(Rectangle((-27.38, z), 54.76, 1.6, fc=c, ec="k", lw=0.5))
    ax.text(0, z + 4.5, lab, ha="center", fontsize=9, color="#222")
def stand(z0, z1):
    for y in (-hy, hy):
        ax.add_patch(Rectangle((y - 2.5, z0), 5, z1 - z0, fc=BRASS, ec="#8a6d1e", lw=0.5))
def corbel(zt, dep, sy):
    for sg in (-1, 1):
        yw = sg * WI
        ax.add_patch(Polygon([(yw, zt), (yw - sg * dep, zt), (yw - sg * dep, zt - 3), (yw, zt - 3 - dep)], closed=True, fc=hot, ec=hot))
        ax.add_patch(Rectangle((sg * sy - 1.55, zt - 4), 3.1, 4, fc=BRASS, ec="#8a6d1e", lw=0.4))
def scr(y, z, L):
    ax.add_patch(Rectangle((y - 2.25, z), 4.5, 1.7, fc=STEEL, ec="k", lw=0.3))
    ax.add_patch(Rectangle((y - 1.25, z - L), 2.5, L, fc=STEEL, ec="none", alpha=0.85))
board(elec.Z_MKS0, "MKS 下段", palette.ELEC["MKS"]); stand(elec.Z_MKS0 + 1.6, elec.Z_MKS1)
board(elec.Z_MKS1, "MKS 中段", palette.ELEC["MKS"]); stand(elec.Z_MKS1 + 1.6, elec.Z_PWR)
board(elec.Z_PWR, "", palette.ELEC["PWR"]); ax.text(0, elec.Z_PWR - 5.5, "統合基板 (IMU つき)", ha="center", fontsize=9, color="#222")
corbel(zib, IBB["corbel_out"], IBB["screw_y"])
for sg in (-1, 1):                                    # 押さえ (統合基板の隅 → 受け)
    ya, yb = sorted([sg * IBB["y_in"], sg * IBB["y_out"]])
    ax.add_patch(Rectangle((ya, zib), yb - ya, IBB["t"], fc=PRINT, ec="k", lw=0.5))
    scr(sg * hy, zib + IBB["t"], 10.0); scr(sg * IBB["screw_y"], zib + IBB["t"], 8.0)
z0 = elec.Z_SHELF
corbel(z0, 8.5, elec.SHELF["screw_y"])
ax.add_patch(Rectangle((-elec.SHELF["arm_w_end"], z0), 2 * elec.SHELF["arm_w_end"], 3, fc=PRINT, ec="k", lw=0.5))
for sg in (-1, 1):
    scr(sg * elec.SHELF["screw_y"], z0 + 3, 6.0)
ax.text(-30, z0 + 1.5, "棚", ha="left", va="center", fontsize=9, color="w", weight="bold")
pi_y0 = elec.PI_Y0
ax.add_patch(Rectangle((pi_y0, elec.Z_PI), 56, 1.4, fc=palette.ELEC["RPi"], ec="k", lw=0.5))
ax.add_patch(Rectangle((pi_y0 + 1.75, elec.Z_PI + 1.4), 14.5, 16, fc="none", ec=palette.ELEC["RPi"], lw=0.8, ls="--"))
ax.text(pi_y0 + 28, elec.Z_PI + 6, "Pi 4", ha="center", fontsize=10, color="#1c4f86", weight="bold")
for y in (pi_y0 + 3.5, pi_y0 + 52.5):
    ax.add_patch(Rectangle((y - 3, z0 + 3), 6, 2, fc=PRINT, ec="k", lw=0.4))
call = [((-WI + 6, zib + 2), (-75, zib + 16), "受け (箱と一体)\nM2.5 インサート"),
        ((-35, zib + 2), (-75, zib - 6), "押さえ (3D プリント)\nM2.5 x 10 と x 8"),
        ((-WI + 4, z0 + 1), (-75, z0 + 12), "棚の受け (箱と一体)\nM2.5 x 6"),
        ((-hy, ZF + 2), (-75, ZF + 10), "床の支柱 (箱と一体)")]
for p, t, s in call:
    ax.annotate(s, p, t, fontsize=9, color="#333", ha="right", va="center", arrowprops=dict(arrowstyle="-", color="#888", lw=0.7))
ax.set_xlim(-108, 62); ax.set_ylim(-70, 62); ax.set_aspect("equal"); ax.axis("off")
ax.text(-54, -68, "右 (-y)", fontsize=9, color=dark); ax.text(54, -68, "左 (+y)", fontsize=9, color=dark, ha="right")
ax.set_title("v0.9 の固定 (前から見た略図, 寸法は実寸)\n統合基板は 4 隅を押さえで側壁へ (IMU の揺れを抑える)。Pi 4 の棚も側壁へ", fontsize=13)
fig.text(0.5, 0.03, "灰色 = 箱と一体。金色 = M2.5 の真ちゅう (スペーサ, インサート)。橙 = 3D プリント。鋼色 = ねじ。"
         "前後の位置は x が違うので重ねて描いている", ha="center", fontsize=9.5, color="#333")
plt.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.07)
fig.savefig(f"{OUT}/mounting_section.png", dpi=100, facecolor="w")
print("saved", OUT)
