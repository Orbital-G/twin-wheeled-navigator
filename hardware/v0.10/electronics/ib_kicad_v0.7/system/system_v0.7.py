"""システムの全体像 (統合基板 v0.7, Pi 4 用)。
統合基板を上から見た 3D の絵 (board_map と同じ) を真ん中に置き, 基板のコネクタから外の機器へ線を引く。
外の機器は名前の箱だけ (絵は重ねない)。使い方: python3 system_v0.7.py  (出力: system_v0.7.png, .svg)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
KI = os.path.join(HERE, "..", "ib", "kicad")                 # 作業用の置き場所
if not os.path.exists(os.path.join(KI, "twr_ib.kicad_pcb")):  # zip の中 (system/ の一つ上が KiCad のフォルダ)
    KI = os.path.join(HERE, "..")
sys.path.insert(0, KI)
import pcbnew
import gen_pcb as g

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]

# ---------------- 色 ----------------
C = dict(pwr="#c0392b", usb="#2b6cb0", rib="#333333", i2c="#2e8b57", mot="#d9822b", enc="#7b4fb0", dbg="#8a96a3", sw="#b8860b")

# ---------------- 基板の絵 (白を透明にする) ----------------
im = np.array(Image.open(os.path.join(KI, "out", "pcb3d_top.png")).convert("RGBA")).astype(np.int16)
white = (im[..., 0] > 236) & (im[..., 1] > 236) & (im[..., 2] > 236)
im[white, 3] = 0
im = im.astype(np.uint8)
s = 1200 / 75.0
uc, vc = g.W / 2, g.H / 2 - 1.2
EXT = [uc - 900 / s, uc + 900 / s, vc - 600 / s, vc + 600 / s]

b = pcbnew.LoadBoard(os.path.join(KI, "twr_ib.kicad_pcb"))
RECT = {}
for fp in b.GetFootprints():
    x0, y0, x1, y1 = g.crt_rect(fp)
    RECT[fp.GetReference()] = (x0 - g.OX, x1 - g.OX, g.H - (y1 - g.OY), g.H - (y0 - g.OY))


def ctr(ref):
    u0, u1, v0, v1 = RECT[ref]; return np.array([(u0 + u1) / 2, (v0 + v1) / 2])


K = 2.2                                          # 基板の絵の倍率 (箱と文字に対して基板を大きく見せる)
RK = {r: tuple(K * np.array(v)) for r, v in RECT.items()}


def ctr(ref):
    u0, u1, v0, v1 = RK[ref]; return np.array([(u0 + u1) / 2, (v0 + v1) / 2])


fig, ax = plt.subplots(figsize=(22, 12.4), dpi=120)
ax.imshow(im, extent=[K * e for e in EXT], zorder=2)

# ---------------- 外の機器の箱 ----------------
def box(x0, y0, w, h, title, body, ec, fc, fs=10.5):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.8,rounding_size=3", fc=fc, ec=ec, lw=1.8, zorder=3))
    ax.text(x0 + 2, y0 + h - 2, title, ha="left", va="top", fontsize=fs + 1.5, weight="bold", color="#1d2a38", zorder=4)
    if body:
        ax.text(x0 + 2, y0 + h - 9.5, body, ha="left", va="top", fontsize=fs, color="#2d3a48", linespacing=1.45, zorder=4)
    return dict(x0=x0, y0=y0, x1=x0 + w, y1=y0 + h)


MKS_TXT = ("J3 電源 (ネジ端子) → F2 → D3 (ジャンパでまたぐ)\nUSB-B → CH340C → ESP32 の UART0\nESP32 (SimpleFOC): PD 約 1 kHz, FOC 数 kHz\n"
           "J4 (motor0) = 股関節 (R20, R26 を 2 mΩ に)\nJ5 (motor1) = 車輪 (10 mΩ のまま)\nJ1, J2 (XH): エンコーダ SPI")
B = {}
B["pi"] = box(10, 140, 131, 34, "Raspberry Pi 4  (積層の上の棚)",
              "方策 100〜200 Hz, 状態推定, Wi-Fi で PC と通信\n電源は J10 の 2, 4 番 (5 V) から。USB-C は使わない\nUSB-A 4 口のうち 2 口を MKS 2 枚へ (残り 2 口と LAN は空き)",
              "#2b6cb0", "#e3eefa")
B["mksL"] = box(-148, 32, 108, 50, "MKS ESP32 FOC V1.0  中段 = 左脚", MKS_TXT, "#3f8f5f", "#e8f5ec", fs=10)
B["mksR"] = box(190, 32, 108, 50, "MKS ESP32 FOC V1.0  下段 = 右脚", MKS_TXT, "#3f8f5f", "#e8f5ec", fs=10)
B["bat"] = box(22, -56, 66, 26, "バッテリ 4S LiPo", "72 x 34 x 27 mm, 12〜16.8 V\nXT60 (メス)", C["pwr"], "#fde8e6")
B["fp"] = box(100, -56, 66, 26, "顔パネル (あとで設計)", "部品はあとで決める\n5 V, 3.3 V, I2C, INT", C["i2c"], "#e4f3e8")
B["btn"] = box(-34, -56, 50, 30, "押しボタン x2 (後面)", "E-Switch PS1024 (φ7.2)\nJ12 電源 / J13 キャリブ", C["sw"], "#fbf3dc", fs=9.5)
B["estop"] = box(190, 100, 108, 34, "緊急停止 (蓋の上, φ16, NC 接点)",
                 "押すと Q5 が切れて MKS 2 枚の電源だけ落ちる\nPi 4 は動いたまま (GPIO26 で読める)\n付けない時は J14 に短絡したプラグ", C["sw"], "#fbf3dc", fs=10)
LEG = {}
for side, x0 in (("L", -148), ("R", 190)):
    LEG[side + "hip"] = box(x0, -4, 51, 20, "股関節 5010 + 5:1", "12 A で約 1.2 N·m", C["mot"], "#fde9d4", fs=9.5)
    LEG[side + "whl"] = box(x0, -33, 51, 20, "車輪 GM3506", "約 0.12 N·m (2 A)", C["mot"], "#fde9d4", fs=9.5)
    LEG[side + "ehip"] = box(x0 + 57, -4, 51, 20, "AS5048A", "股関節の出力軸", C["enc"], "#ece4f6", fs=9.5)
    LEG[side + "ewhl"] = box(x0 + 57, -33, 51, 20, "AS5048A", "3506 に付属", C["enc"], "#ece4f6", fs=9.5)
    ax.text(x0 - 0.5, -39, ("左脚" if side == "L" else "右脚") + " (モータとエンコーダの線は側壁の穴から脚へ)", fontsize=10, color="#555", va="top")


# ---------------- 線 ----------------
def line(pts, col, lw=2.4, ls="-", label=None, lpos=0.5, lseg=None, ha="center", va="bottom", dxy=(0, 1.2), fs=10, z=5):
    pts = np.array(pts, float)
    ax.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=z)
    ax.plot(*pts[0], "o", ms=5.5, color=col, zorder=z + 1)
    ax.plot(*pts[-1], "o", ms=5.5, color=col, zorder=z + 1)
    if label:
        k = lseg if lseg is not None else (len(pts) // 2 - 1 if len(pts) > 2 else 0)
        p = pts[k] + lpos * (pts[k + 1] - pts[k]) + np.array(dxy)
        ax.text(*p, label, ha=ha, va=va, fontsize=fs, color=col, zorder=7, linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.92))


def mark(ref, col, text, tx, ty, ha="center"):
    u0, u1, v0, v1 = RK[ref]
    ax.add_patch(Rectangle((u0, v0), u1 - u0, v1 - v0, fill=False, ec=col, lw=2.2, zorder=4))
    ax.text(K * tx, K * ty, text, ha=ha, va="center", fontsize=10, color="w", weight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.2", fc=col, ec="none", alpha=0.92))


# 基板の上のコネクタの印 (位置は基板の mm)
mark("J10", C["rib"], "J10  40 ピン (箱型ヘッダ)", 22.0, 40.4)
mark("J1", C["pwr"], "J1 XT60", 26.0, 8.0)
mark("J2", C["pwr"], "J2 VH", 46.7, 50.0)
mark("J3", C["pwr"], "J3 VH", 11.6, 5.0)
mark("J4", C["i2c"], "J4", 65.6, 21.0)
mark("J12", C["sw"], "J12", 2.6, 34.6)
mark("J13", C["sw"], "J13", 2.6, 19.4)
mark("J14", C["sw"], "J14", 66.0, 45.6)
mark("Q5", C["pwr"], "Q5", 48.6, 24.6)
mark("J9", C["dbg"], "J9 UART\n(デバッグ)", 12.5, 51.4)
mark("J11", C["i2c"], "J11", 48.6, 36.0)
ax.text(K * 31.7, K * 25.6, "IMU  LSM6DSO32\nJ11 から PH-SH の線\n(I2C 0x6A)", ha="center", va="center", fontsize=10, color="w", zorder=6)

# 電源 (赤)
x1 = ctr("J1")[0]
line([(x1, K * -3.0), (x1, B["bat"]["y1"])], C["pwr"], lw=3.4, label="XT60 (シリコン線)", dxy=(2.5, 0), ha="left", va="center")
j3 = ctr("J3"); j2 = ctr("J2")
line([(RK["J3"][0], j3[1]), (-10, j3[1]), (-10, 46), (B["mksL"]["x1"], 46)], C["pwr"], lw=3.4,
     label="J3 (VH 2P)\n→ 左脚 MKS\n(18 AWG)", lseg=1, lpos=0.4, dxy=(-2.0, 0), ha="right", va="center")
line([(j2[0], RK["J2"][3]), (j2[0], 128), (172, 128), (172, 46), (B["mksR"]["x0"], 46)], C["pwr"], lw=3.4,
     label="J2 (VH 2P, 18 AWG) → 右脚 MKS", lseg=1, lpos=0.5, dxy=(0, 1.2))
# リボン線
j10 = ctr("J10")
line([(j10[0], RK["J10"][3]), (j10[0], B["pi"]["y0"])], C["rib"], lw=5.5,
     label="40 ピンのリボン線\n約 150 mm, 1 番どうし", dxy=(-2.5, 11.0), ha="right", va="center")
# USB (青): Pi 4 の USB-A から MKS へ直結
line([(B["pi"]["x0"], 148), (-20, 148), (-20, 70), (B["mksL"]["x1"], 70)], C["usb"], lw=2.8,
     label="USB (A-B, L 型)\nCH340 の UART", lseg=1, lpos=0.24, dxy=(2.0, 0), ha="left", va="center")
line([(B["pi"]["x1"], 148), (302, 148), (302, 70), (B["mksR"]["x1"], 70)], C["usb"], lw=2.8,
     label="USB (A-B, L 型)  CH340 の UART 921600 baud", lseg=0, lpos=0.62, dxy=(0, 1.2), ha="center", va="bottom")
# I2C (緑): 前面パネル
j4 = ctr("J4")
line([(RK["J4"][1], j4[1]), (160, j4[1]), (160, B["fp"]["y1"])], C["i2c"], lw=2.6,
     label="J4 (PH 6P)\n5 V, 3.3 V,\nI2C, INT", lseg=1, lpos=0.83, dxy=(-2.0, 0), ha="right", va="center")
# スイッチ (黄土色): 電源とキャリブは後面, 緊急停止は蓋の上
for ref, xx in (("J12", -14), ("J13", -20)):
    jj = ctr(ref)
    line([(RK[ref][0], jj[1]), (xx, jj[1]), (xx, B["btn"]["y1"])], C["sw"], lw=2.2)
ax.text(-22, -14, "J12, J13\n(PH 2P)", ha="right", va="center", fontsize=10, color=C["sw"], zorder=7,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.92))
j14 = ctr("J14")
line([(RK["J14"][1], j14[1]), (182, j14[1]), (182, 117), (B["estop"]["x0"], 117)], C["sw"], lw=2.4,
     label="J14 (PH 2P)\nNC ループ", lseg=1, lpos=0.5, dxy=(-2.0, 0), ha="right", va="center")
# モータの 3 相 (橙) とエンコーダ (紫)
for side in "LR":
    mk = B["mks" + side]
    hip, whl, eh, ew = LEG[side + "hip"], LEG[side + "whl"], LEG[side + "ehip"], LEG[side + "ewhl"]
    line([(hip["x0"] + 22, mk["y0"]), (hip["x0"] + 22, hip["y1"])], C["mot"], lw=2.8, label="3 相", dxy=(1.5, 0), ha="left", va="center")
    line([(hip["x0"] + 6, mk["y0"]), (hip["x0"] + 6, 24), (-4 + hip["x0"] - 2, 24), (hip["x0"] - 6, whl["y0"] + 9), (whl["x0"], whl["y0"] + 9)], C["mot"], lw=2.8)
    line([(eh["x0"] + 22, mk["y0"]), (eh["x0"] + 22, eh["y1"])], C["enc"], lw=2.2, label="SPI", dxy=(1.5, 0), ha="left", va="center")
    if side == "L":     # 左脚: 箱の間を下りる (右側は J3 の線と札の場所)
        xg = (hip["x1"] + eh["x0"]) / 2
        line([(xg, mk["y0"]), (xg, ew["y0"] + 9), (ew["x0"], ew["y0"] + 9)], C["enc"], lw=2.2)
    else:
        line([(eh["x1"] - 6, mk["y0"]), (eh["x1"] - 6, 24), (ew["x1"] + 6, 24), (ew["x1"] + 6, ew["y0"] + 9), (ew["x1"], ew["y0"] + 9)], C["enc"], lw=2.2)

# ---------------- 40 ピンの使い方 (表) ----------------
PINS = [("2, 4", "5 V", "5 V 降圧から Pi 4 へ給電"), ("1, 17", "3.3 V", "INA226, IMU, 顔パネル, 緊急停止"),
        ("3, 5", "GPIO2, 3", "I2C (INA226 0x40, IMU 0x6A, 顔パネル)"), ("7", "GPIO4", "電源ボタンが押された"),
        ("11", "GPIO17", "電源を切る (シャットダウンの後)"), ("13", "GPIO27", "INA226 の ALERT"),
        ("15", "GPIO22", "顔パネルの INT"), ("16", "GPIO23", "IMU の INT (TP2 から線を足す)"),
        ("18", "GPIO24", "状態 LED (D8, 青)"), ("8, 10", "GPIO14, 15", "UART → J9 (デバッグ)"), ("12", "GPIO18", "TP1 (予備)"),
        ("29", "GPIO5", "キャリブのボタン (J13, 押すと 0)"), ("37", "GPIO26", "緊急停止 (J14, 1 = モータに電源)")]
tx, ty = -148, 176
ax.add_patch(FancyBboxPatch((tx, 88), 108, ty - 88, boxstyle="round,pad=0.8,rounding_size=3", fc="#f7f8fa", ec="#8a96a3", lw=1.2, zorder=3))
ax.text(tx + 2, ty - 1.5, "J10 の使い方 (Pi 4 の 40 ピンと同じ番号)", fontsize=11, weight="bold", color="#333", va="top", zorder=6)
for k, (pn, gp, use) in enumerate(PINS):
    y = ty - 10 - k * 5.9
    for dx, t in ((2, pn), (15, gp), (37, use)):
        ax.text(tx + dx, y, t, fontsize=9.5, color="#333", va="top", zorder=6)

# ---------------- 凡例とタイトル ----------------
hs = [Line2D([], [], color=C["pwr"], lw=3.4, label="電源 (電池, MKS へ)"), Line2D([], [], color=C["rib"], lw=5, label="40 ピンのリボン線"),
      Line2D([], [], color=C["usb"], lw=2.6, label="USB (Pi 4 → MKS, 直結)"), Line2D([], [], color=C["i2c"], lw=2.4, label="I2C などの信号"),
      Line2D([], [], color=C["mot"], lw=2.6, label="モータの 3 相"), Line2D([], [], color=C["enc"], lw=2.0, label="エンコーダ (SPI)"),
      Line2D([], [], color=C["sw"], lw=2.2, label="スイッチ"),
      ]
ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=7, fontsize=11, frameon=False)
ax.set_title("Twin-Wheeled Robot  システムの全体像 (統合基板 v0.7, Raspberry Pi 4, 2026-12-03)\n"
             "真ん中は統合基板を上から見た図 (右が胴体の前, 上が左)。外の機器は箱で示し, 線はつながりだけを表す (箱の中の実際の通り道は hardware v0.10 の配置図)",
             fontsize=13.5)
ax.set_xlim(-160, 310); ax.set_ylim(-62, 180); ax.set_aspect("equal"); ax.axis("off")
for ext in ("png", "svg"):
    fig.savefig(os.path.join(HERE, f"system_v0.7.{ext}"), bbox_inches="tight", facecolor="w")   # 置き場所と同じフォルダへ
print("saved system_v0.7")
