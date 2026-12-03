"""v0.7: M3 熱圧入インサートの位置と穴の寸法の図
使い方: python3 -I inserts_fig.py <出力 png>
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TWR_VARIANT", "nospring")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch
import layout4 as LY, actuator as ACT
from ver import VERSION
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
OUT = sys.argv[1]
P = ACT.P; INS = P["insert"]
b = LY.BODY
R = lambda p: np.array([-p[0], p[1]])          # F (x 後ろ) -> R (x 前) の側面図
A, P1, P2, B = R(LY.A), R(LY.P1), R(LY.P2), R(LY.B)
RED, BLU, GRY = "#d0392b", "#2b6cb0", "#888"

fig = plt.figure(figsize=(18, 10.5))
# ---- (a) 右の側面
ax = fig.add_axes([0.03, 0.30, 0.50, 0.62])
x0, x1 = -b["x1"], -b["x0"]
ax.add_patch(FancyBboxPatch((x0, b["z0"]), x1 - x0, b["z1"] + b["lid_t"] - b["z0"], boxstyle="round,pad=0,rounding_size=3", fc="#eef1f4", ec="#555"))
ax.plot([x0, x1], [b["z1"], b["z1"]], color="#999", lw=0.8)
ax.add_patch(Circle(A, 37, fc="none", ec=GRY, ls="--")); ax.add_patch(Circle(A, 20, fc="#ffffff", ec="#555"))
ax.text(A[0], b["z1"] + 8, "破線: アクチュエータの取付フランジ (箱の内側)", ha="center", fontsize=9, color="#555")
def mark(p, c=RED, s="", dx=4, dy=3, ha="left"):
    ax.add_patch(Circle(p, 2.3, fc=c, ec="k", lw=0.6, zorder=5))
    if s: ax.text(p[0] + dx, p[1] + dy, s, fontsize=9, color=c, ha=ha, zorder=6)
for k in range(4):
    an = np.radians(90 * k)
    mark(A + 33 * np.array([np.cos(an), np.sin(an)]))
ax.text(x0 + 4, b["z0"] - 14, "① 取付フランジ x4: 外から M3x8 (ボタンヘッド), インサートはフランジ側", fontsize=9, color=RED)
mark(P1, s="② P1", dx=4, dy=-1); mark(P2, s="② P2", dy=4)
mark(B, BLU, s="③ B 軸 (ばね無し版のみ)", dx=-4, dy=-1, ha="right")
for (xf, yf) in LY.lid_screw_xy():
    if yf < 0: mark(np.array([-xf, b["z1"] - 3]), "#7a4fb0")
ax.text(x1 - 4, b["z1"] - 13, "④ 蓋 x4 (四隅の吊りボス)\n上から M3x8 皿ねじ", fontsize=9, color="#7a4fb0", ha="right")
ax.annotate("", xy=(x1 + 14, b["z0"] - 6), xytext=(x1 - 10, b["z0"] - 6), arrowprops=dict(arrowstyle="->"))
ax.text(x1 + 2, b["z0"] - 12, "前", fontsize=10, ha="center")
ax.set_xlim(x0 - 10, x1 + 75); ax.set_ylim(b["z0"] - 18, b["z1"] + 50); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(a) 胴体の右側面 (外から見た図)。● がインサートの位置 (左右対称)", fontsize=12)
# ---- (b) アクチュエータの端面 (箱の内側から)
ax = fig.add_axes([0.55, 0.30, 0.42, 0.62])
ax.add_patch(Circle((0, 0), P["flange_od"] / 2, fc="#e6eaee", ec="#555")); ax.add_patch(Circle((0, 0), P["shell_od"] / 2, fc="#d5dbe1", ec="#555"))
for k in range(4):
    an = np.radians(45 + 90 * k); p = P["joint_bolt_r"] * np.array([np.cos(an), np.sin(an)])
    ax.add_patch(Circle(p, P["lug_r"], fc="#c9d1d9", ec="#555")); ax.add_patch(Circle(p, INS["d"] / 2, fc=RED, ec="k"))
    an0 = np.radians(90 * k); q = (P["flange_pcd"] / 2) * np.array([np.cos(an0), np.sin(an0)])
    ax.add_patch(Circle(q, INS["d"] / 2, fc=RED, ec="k"))
    c = (P["crank_pcd"] / 2) * np.array([np.cos(an), np.sin(an)])
    ax.add_patch(Circle(c, INS["d"] / 2, fc="#e08020", ec="k"))
ax.add_patch(Circle((0, 0), P["hub_d"] / 2, fc="none", ec="#e08020", ls="--"))
ax.text(0, 39.5, "① 取付フランジ x4 (PCD 66, フランジ裏に耳 φ7.8)", ha="center", fontsize=9, color=RED)
ax.text(26, -36, "⑤ 後ろカップ → リングキャップ x4\n(半径 29.75, 外へ 1 mm の耳 φ8.4)\n後ろから M3x30", fontsize=9, color=RED)
ax.text(-48, -8, "⑥ 出力ハブの端面 x4\n(PCD 20, 破線は φ30 のハブ)\nクランクを M3x10 で", fontsize=9, color="#c06010")
ax.set_xlim(-52, 52); ax.set_ylim(-48, 46); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(b) 5010 + 5:1 アクチュエータ (軸方向から, 左右とも同じ)", fontsize=12)
# ---- (c) 穴の断面
ax = fig.add_axes([0.03, 0.02, 0.22, 0.26])
d, h, td, tl = INS["d"], INS["depth"], INS["tail_d"], INS["tail"]
ax.add_patch(Rectangle((-8, -12), 16, 12, fc="#e6eaee", ec="#555"))
ax.add_patch(Rectangle((-d / 2, -h), d, h, fc="w", ec="k")); ax.add_patch(Rectangle((-td / 2, -h - tl), td, tl, fc="w", ec="k"))
ax.annotate("", xy=(-d / 2, 1.2), xytext=(d / 2, 1.2), arrowprops=dict(arrowstyle="<->")); ax.text(0, 1.6, f"φ{d}", ha="center", fontsize=10)
ax.annotate("", xy=(5.2, 0), xytext=(5.2, -h), arrowprops=dict(arrowstyle="<->")); ax.text(5.6, -h / 2, f"{h:.0f}", fontsize=10, va="center")
ax.annotate("", xy=(5.2, -h), xytext=(5.2, -h - tl), arrowprops=dict(arrowstyle="<->")); ax.text(5.6, -h - tl / 2, f"{tl:.0f} (φ{td})", fontsize=9, va="center")
ax.text(-7.6, -14.5, "長さ 5.7 以下のインサートを想定。\n周りの肉は 1.6 以上 (ボス φ7.8 以上)", fontsize=9)
ax.set_xlim(-9, 13); ax.set_ylim(-17, 4); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(c) M3 インサートの穴 (共通)", fontsize=12)
# ---- (d) 表
ax = fig.add_axes([0.27, 0.0, 0.72, 0.28]); ax.axis("off")
rows = [["①", "アクチュエータの取付フランジ", "8", "M3x8 ボタンヘッド (箱の外から)", "v0.6 はナット前提の通し穴。フランジ裏に耳を足した"],
        ["②", "外側プレートの支柱 P1, P2 (箱の側壁)", "4", "M3x35 (外側プレート + 支柱 24)", "v0.6 は φ2.5 (タップ下穴)"],
        ["③", "B 軸 (ばね無し版, 箱の側壁)", "2", "M3x35", "v0.6 は φ4.0"],
        ["④", "蓋 (箱の四隅)", "4", "M3x8 皿ねじ", "v0.7 で新規 (v0.6 は蓋を留めていなかった)"],
        ["⑤", "後ろカップ → リングキャップ", "8", "M3x30", "v0.6 は φ2.6 (タップ下穴)。外に耳を足した"],
        ["⑥", "出力ハブの端面 (クランク)", "8", "M3x10", "v0.6 は φ4.0"],
        ["", "合計 (ばね無し版)", "34", "", "ばね版は ③ が無く 32"]]
t = ax.table(cellText=rows, colLabels=["", "場所", "数", "ボルト", "v0.6 からの変更"], loc="center", cellLoc="left", colWidths=[0.03, 0.30, 0.05, 0.27, 0.40])
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.55)
fig.suptitle(f"Twin-Wheeled Robot {VERSION}  M3 の受け側は全部 熱圧入インサート (下穴 φ{d})", fontsize=15)
fig.savefig(OUT, dpi=130, bbox_inches="tight")
print("ok")
