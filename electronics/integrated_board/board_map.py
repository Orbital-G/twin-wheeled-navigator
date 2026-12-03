"""上から見た 3D の絵に, 部品をブロックごとに色分けした枠と名前を重ねる"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import pcbnew
from parts import PARTS, BLOCKS
import gen_pcb as g

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
HERE = os.path.dirname(os.path.abspath(__file__))
img = Image.open(os.path.join(HERE, "out", "pcb3d_top.png"))
s = 1200 / 75.0                                  # px/mm (縦 75 mm を 1200 px)
uc, vc = g.W / 2, g.H / 2 - 1.2
ext = [uc - 900 / s, uc + 900 / s, vc - 600 / s, vc + 600 / s]
COL = {1: "#e8590c", 2: "#d6336c", 3: "#7048e8", 4: "#c92a2a", 5: "#1c7ed6", 6: "#2b8a3e", 7: "#868e96", 8: "#111111"}
SHORT = {1: "電源の入口", 2: "電源ボタン", 3: "電流と電圧", 4: "保護と分配", 5: "5 V 電源", 6: "緊急停止 (モータの電源)", 7: "コネクタ", 8: "Pi 4 へ 40 ピン"}

b = pcbnew.LoadBoard(os.path.join(HERE, "twr_ib.kicad_pcb"))
blk = {p["ref"]: p["block"] for p in PARTS}
asm = {p["ref"]: p.get("asm") for p in PARTS}
fig, ax = plt.subplots(figsize=(15, 10), dpi=130)
ax.imshow(img, extent=ext)
BIG = {"J1": "J1 XT60\nバッテリ", "J2": "J2 VH\n右脚 MKS", "J3": "J3 VH\n左脚 MKS", "J4": "J4\n顔\nパネル",
       "J9": "J9 UART", "J11": "J11 IMU", "J12": "J12\n電源", "J13": "J13\nキャリブ", "J14": "J14\n停止", "Q5": "Q5", "J10": "J10  Pi 4 へ 40 ピンのリボン線 (2x20 箱型ヘッダ)", "C3": "C3 220µ", "L1": "L1",
       "U1": "U1\nINA226", "U2": "U2", "Q1": "Q1", "Q2": "Q2", "R3": "R3 2mΩ",
       "F1": "F1 10A", "F2": "F2 10A", "D2": "D2 TVS", "F3": "F3"}
for fp in b.GetFootprints():
    ref = fp.GetReference()
    if ref.startswith("H") or ref not in blk: continue
    x0, y0, x1, y1 = g.crt_rect(fp)
    u0, u1 = x0 - g.OX, x1 - g.OX; v0, v1 = g.H - (y1 - g.OY), g.H - (y0 - g.OY)
    c = COL[blk[ref]]
    hand = asm.get(ref) in ("手", "手持ち")
    ax.add_patch(Rectangle((u0, v0), u1 - u0, v1 - v0, fill=False, ec=c, lw=2.0 if hand else (1.6 if ref in BIG else 1.0), ls=(0, (3, 2)) if hand else "-"))
    if ref in BIG:
        ax.text((u0 + u1) / 2, (v0 + v1) / 2, BIG[ref], ha="center", va="center", fontsize=8, color="w",
                weight="bold", bbox=dict(boxstyle="round,pad=0.15", fc=c, ec="none", alpha=0.85))
    else:
        ax.text(u1 + 0.1, (v0 + v1) / 2, ref, ha="left", va="center", fontsize=5.5, color=c, weight="bold")
ax.text(31.7, 25.6, "IMU モジュール\n(別に買う, スペーサ 3 mm の上)", ha="center", va="center", fontsize=9, color="w")
# 外の注記
notes = [((7, 2), (-22, -3), "J3 (VH) の線は真下の\n左脚 MKS (中段) の電源端子へ"),
         ((25.5, -2), (8, -9), "バッテリの XT60 は右の側面から差す"),
         ((46.7, 55), (44, 61.5), "J2 (VH) の線は 2 段下の右脚 MKS (下段) の電源端子へ"),
         ((26, 45.4), (-2, 61.5), "J10 からリボン線 (40 ピン, 150 mm) で上の棚の Pi 4 へ\n5 V も 2, 4 番で Pi 4 へ送る"),
         ((68.5, 21), (71, 26), "J4 (PH 6P): 顔パネル\n(5 V, 3.3 V, I2C, 割り込み)"),
         ((68.5, 39.5), (71, 34), "J14 (PH 2P): 緊急停止の NC 接点\n(蓋の上。開くとモータの電源だけ切れる)"),
         ((0, 30.5), (-20, 22), "J12 (PH 2P): 電源ボタン (後面)\nJ13 (PH 2P): キャリブレーション (後面)"),
         ((48.5, 24.5), (71, 48), "Q5: MKS への電源を切る P-ch\n(JLC が付ける)"),
         ((59, 13), (71, 12), "ラッチ (EN 側): 押すと入る, VSYS で保持"),
         ((10, 26), (-20, 30), "5 V 降圧 (AP63301Q): 電池 → 5.04 V 3 A\n(Pi 4, 顔パネル)"),
         ((3, 42), (-20, 43), "LED: 緑 5 V / 青 Pi の状態"),
         ((12, 51), (-20, 54), "J9: Pi の UART (デバッグ用)")]
for xy, xt, t in notes:
    ax.annotate(t, xy=xy, xytext=xt, fontsize=9, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#444", lw=0.8))
hs = [plt.Line2D([], [], color=COL[k], lw=6, label=f"{k} {SHORT[k]}") for k in COL]
hs += [plt.Line2D([], [], color="#333", lw=1.2, label="実線: JLC が付ける"), plt.Line2D([], [], color="#333", lw=2.0, ls=(0, (3, 2)), label="破線: 自分で付ける")]
ax.legend(handles=hs, loc="lower right", fontsize=9, framealpha=0.95, title="ブロック (部品表と同じ)", title_fontsize=9)
ax.set_xlim(-22, 92); ax.set_ylim(-12, 64); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("統合基板 v0.7 (Pi 4 用)  上から見た図 (KiCad の配置から作った 3D, 68.5 x 54.76 mm, 右が胴体の前, 上が左)\n"
             "配置は仮。配線はまだ。枠は部品の占有範囲 (コートヤード)。実線は JLC, 破線は自分で付ける部品 (THT と手で付けやすい SMD だけ)", fontsize=11)
out = os.path.join(HERE, "out", "board_map.png")
fig.savefig(out, bbox_inches="tight", facecolor="w"); print("saved", out)
