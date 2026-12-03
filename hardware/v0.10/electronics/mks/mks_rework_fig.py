"""MKS ESP32 FOC V1.0 の改造の図 (どの部品を替えるか)
元の絵: pcb_top_raw.png (MKS-ESP32FOC の MKS-ESP32-FOC-V1.0 ブランチの基板 PDF の上面)
部品の対応は回路図 (同じブランチの schematic.pdf) で確かめた:
  J4 = モータ 0 (phaseA0..C0, EG2133 U6)。R20 = J4 の 1 番 (相 A, INA181 U23 → CURRENT0_A → IO39), R26 = J4 の 2 番 (相 B, U21 → CURRENT0_B → IO36)
  J5 = モータ 1 (U7)。R21, R27 (U20, U22 → IO35, IO34)
  J4 の FET: U8, U12, U16 がハイサイド (VC1 側), U10, U14, U18 がローサイド
使い方: python3 mks_rework_fig.py  → mks_rework_v2.png
"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
HERE = os.path.dirname(os.path.abspath(__file__))
img = Image.open(f"{HERE}/pcb_top_raw.png").convert("RGB")
W, H = img.size
K = W / 2000.0                     # 座標は 2000 px 幅で読んだ値


def box(ax, x0, y0, x1, y1, ec, lw=4, fc="none", ls="-", alpha=1.0, z=3):
    ax.add_patch(Rectangle((x0 * K, y0 * K), (x1 - x0) * K, (y1 - y0) * K, fill=fc != "none", fc=fc, ec=ec, lw=lw, ls=ls,
                           alpha=alpha, zorder=z))


def tag(ax, x, y, s, c, ha="center", va="center", fs=17):
    ax.text(x * K, y * K, s, ha=ha, va=va, fontsize=fs, weight="bold", color="w", zorder=6,
            bbox=dict(boxstyle="round,pad=0.3", fc=c, ec="none"))


RED, BLUE, ORG, GRAY, WIRE = "#d62828", "#1f5fbf", "#e8890c", "#7d858d", "#b5651d"
fig = plt.figure(figsize=(21, 11.2))
ax = fig.add_axes([0.005, 0.03, 0.56, 0.86])
ax.imshow(img); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

# 薄い白で全体を落とし, 触る所を目立たせる
ax.add_patch(Rectangle((0, 0), W, H, fc="white", alpha=0.35, ec="none", zorder=2))

# モータ端子の割り当て
box(ax, 222, 16, 648, 241, "#2a7a3a", lw=3, z=3)
box(ax, 655, 16, 1081, 241, GRAY, lw=3, ls="--", z=3)
ax.text(435 * K, 160 * K, "J4 = 股関節 5010\n(モータ 0)", ha="center", va="center", fontsize=14, weight="bold", color="#2a7a3a", zorder=6,
        linespacing=1.2, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
ax.text(868 * K, 160 * K, "J5 = 車輪 3506 (モータ 1)\nR27, R21 はそのまま", ha="center", va="center", fontsize=13, weight="bold", color="#555",
        zorder=6, linespacing=1.2, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))

# ① 電流検出抵抗 (J4 側) を 2 mΩ に
for x0, x1 in ((408, 472), (575, 640)):
    box(ax, x0 - 4, 278, x1 + 4, 415, RED, lw=5, fc=RED, alpha=0.18, z=3)
    box(ax, x0 - 4, 278, x1 + 4, 415, RED, lw=5, z=4)
tag(ax, 524, 448 - 20, "①", RED)
# 車輪側はそのまま
for x0, x1 in ((846, 911), (1011, 1076)):
    box(ax, x0 - 4, 278, x1 + 4, 415, GRAY, lw=3, ls="--", z=4)

# ③ INA181 (J4 側) の刻印
for x0, x1 in ((318, 408), (486, 575)):
    box(ax, x0, 322, x1, 375, BLUE, lw=3.5, z=4)
tag(ax, 300, 300, "③", BLUE)

# ④ J4 側の FET 6 個 (温度を測る所)
box(ax, 238, 424, 650, 644, ORG, lw=4, ls=(0, (6, 3)), z=4)
tag(ax, 214, 534, "④", ORG)

# ② D3 をまたぐ線
box(ax, 486, 1238, 602, 1320, RED, lw=5, z=4)
ax.plot([496 * K, 510 * K, 545 * K, 580 * K, 594 * K], [1279 * K, 1222 * K, 1205 * K, 1222 * K, 1279 * K], color=WIRE, lw=7,
        solid_capstyle="round", zorder=5)
for x in (496, 594):
    ax.plot(x * K, 1279 * K, "o", ms=13, mfc="#c0c0c0", mec="#555", zorder=6)
tag(ax, 440, 1205, "②", RED)
ax.text(545 * K, 1195 * K, "AWG20", ha="center", va="bottom", fontsize=12, color=WIRE, weight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

# ③ F2 の刻印
box(ax, 628, 1248, 764, 1318, BLUE, lw=3.5, z=4)
tag(ax, 800, 1240, "③", BLUE)

ax.set_title("部品面 (上面)。モータ端子 J4, J5 を上にして見た図", fontsize=13, color="#555", loc="left")

# ---------------- 右の説明 ----------------
tx = fig.add_axes([0.575, 0.03, 0.42, 0.86]); tx.axis("off")
y = 1.0
def head(s, c="#1d2a38"):
    global y
    tx.text(0, y, s, fontsize=17, weight="bold", color=c, va="top", transform=tx.transAxes); y -= 0.055
def line(s, c="#1d2a38", fs=14, dy=None, indent=0.0):
    global y
    n = s.count("\n") + 1
    tx.text(indent, y, s, fontsize=fs, color=c, va="top", linespacing=1.45, transform=tx.transAxes)
    y -= (dy if dy is not None else 0.036 * n) + 0.012
def badge(s, c):
    tx.text(0, y + 0.002, s, fontsize=15, weight="bold", color="w", va="top", transform=tx.transAxes,
            bbox=dict(boxstyle="round,pad=0.25", fc=c, ec="none"))

head("作業 (MKS 2 枚とも同じ)")
badge("①", RED); line("替える: R20, R26 (J4 の相 A, B の電流検出抵抗)\n10 mΩ → 2 mΩ 1206 1 W (Bourns CRF1206-FZ-R002ELF)\n外した 10 mΩ は袋に入れて保管する (戻せる)", indent=0.055)
badge("②", RED); line("またぐ: D3 (SS54, 逆接続保護) の両端を AWG20 の\n短い線ではんだでつなぐ。D3 は外さない (線を外せば戻る)", indent=0.055)
badge("③", BLUE); line("刻印を見る: F2 (ヒューズの電流定格)\nU21, U23 (INA181 の倍率。回路図は A1 = 20 倍, サンプルは 50 倍)", indent=0.055)
badge("④", ORG); line("温度を測る所 (12 A の試験): J4 側の FET 6 個\n上の列 U18, U14, U10 = ローサイド (ゲート約 5 V)\n下の列 U16, U12, U8 = ハイサイド (ゲート約 4.6 V)\nハイサイドだけ熱ければ, ゲート電圧の不足が効いている", indent=0.055)
line("触らない: R21, R27 (J5 = 車輪, 10 mΩ のまま), D6 (TVS)", c="#555", indent=0.055)
y -= 0.02
head("始める前に (電源を外してテスタで)")
line("・R20 の片側と J4 の 1 番, R26 の片側と J4 の 2 番が導通 (0 Ω) か\n・統合基板の逆接続保護 (Q1, Q2) が働くのを確かめてから D3 をまたぐ\n   (またいだ後は MKS 単体に逆向きの電源をつながない)", fs=13.5)
y -= 0.01
head("ファーム (SimpleFOC)")
line("モータ 0 (J4, 股関節):  InlineCurrentSense(0.002, 倍率, 39, 36)\nモータ 1 (J5, 車輪):    InlineCurrentSense(0.01, 倍率, 35, 34)\n12 A は 0.5 秒まで, 超えたら 6 A に戻す", fs=13.5)
y -= 0.01
head("部品")
line("2 mΩ 1206 1 W を 4 個 (2 枚分。DigiKey で 10 個買う), AWG20 の線 少し", fs=13.5)

fig.text(0.005, 0.985, "MKS ESP32 FOC V1.0 の改造: 股関節側の電流検出抵抗の交換と D3 のバイパス", fontsize=21, weight="bold", va="top")
fig.text(0.005, 0.94, "部品番号と配線は MKS-ESP32FOC (MKS-ESP32-FOC-V1.0 ブランチ) の回路図と基板 PDF で確認した。"
         "R20 = J4 の 1 番 (U23 → IO39), R26 = J4 の 2 番 (U21 → IO36)", fontsize=12.5, color="#555", va="top")
out = f"{HERE}/mks_rework_v2.png"
fig.savefig(out, dpi=100, facecolor="w")
print("saved", out)
