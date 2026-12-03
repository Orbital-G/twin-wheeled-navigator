"""箱の中の電装の配置図 (蓋や手前の壁を外した図, 部品名の引き出し線つき) と前面パネル, 積層の寸法
使い方: python3 -I elec_views.py ../out6_nospring "バネなし"
出力: <OUT>/views/electronics_{iso,top,side,rear,stack}.png, electronics_sheet.png, electronics_space.json
"""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mjrender, palette, elec
from ver import VERSION
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
OUT = sys.argv[1]; LABEL = sys.argv[2] if len(sys.argv) > 2 else ""
VDIR = f"{OUT}/views"; os.makedirs(VDIR, exist_ok=True)
D = json.load(open(f"{OUT}/model_data.json"))

# 胴体 (base リンク) の部品だけ。外側プレートなど壁の外の部品は外す
SKIP = ("outer_plate", "post_", "hip_encoder_cap", "AS5048A_hip", "bolt_B", "spacer_B", "body_lid", "ins_M2_enc", "act_ins_M3_hub")
COL = dict(ins_="#c8a040") | palette.ELEC | dict(body_box="#c9d0d6", act_shell="#9aa3ad", act_motor="#4d555e", act_="#5b8fd1",
                          spring_F7556="#444444", spring_stop="#777777", spring_arm="#e0a020")
def color(nm):
    for k, v in COL.items():
        if nm.startswith(k): return v
    return "#999999"
parts = {}
for link, nm, mat, g in D["report"]:
    if link != "base" or nm.startswith(SKIP): continue
    parts[nm] = trimesh.load(f"{OUT}/parts_stl/{nm}.stl")
box = parts["body_box"]
blo, bhi = box.bounds
T = 2.5
ilo = np.array([blo[0] + T, blo[1] + T, blo[2] + T]); ihi = np.array([bhi[0] - T, bhi[1] - T, bhi[2] - 2.5])   # 内寸 (上は蓋の縁の下)

def cut(mesh, origin, normal):
    s = mesh.slice_plane(origin, normal)
    return s if s is not None and len(s.faces) else None

def items_for(view):
    out = []
    for nm, m in parts.items():
        if view == "stack" and nm.startswith(("battery", "FP_")): continue
        if view in ("iso", "side") and nm.startswith("ins_M3_") and nm.endswith("_R"): continue     # 外した右の壁のインサート
        if nm == "body_box":
            if view in ("iso", "side"): m = cut(m, [0, blo[1] + T + 1.0, 0], [0, 1, 0])           # 右 (-y) の壁を外す
            if view == "stack": m = cut(m, [bhi[0] - T - 1.0, 0, 0], [-1, 0, 0])                  # 前 (+x) の壁を外す
            if m is None: continue
        out.append((m.vertices, m.faces, color(nm)))
    return out

ctr = (blo + bhi) / 2
ext = 1.10 * max(bhi - blo)
iso_ex, iso_ey = mjrender.cam_axes((1, -1, 1))
CAMS = dict(iso=(iso_ex, iso_ey, 1.12 * ext, ctr),
            top=(np.array([0, 1, 0]), np.array([-1, 0, 0]), ext, ctr),
            side=(np.array([1, 0, 0]), np.array([0, 0, 1]), ext, ctr),
            rear=(np.array([0, -1, 0]), np.array([0, 0, 1]), ext, ctr),
            stack=(np.array([0, 1, 0]), np.array([0, 0, 1]), ext, ctr))
imgs = {v: mjrender.render(items_for(v), {v: c}, size=2000)[v] for v, c in CAMS.items()}

def P(p, view):
    ex, ey, _, c = CAMS[view]; p = np.asarray(p, float) - c
    return np.array([p @ ex, p @ ey])
def bb(nm): return parts[nm].bounds
def mid(nm): lo, hi = bb(nm); return (lo + hi) / 2
def face(nm, ax_, s):
    """部品の外接箱の, 軸 ax_ の s 側 (+1/-1) の面の中心"""
    lo, hi = bb(nm); p = (lo + hi) / 2; p[ax_] = hi[ax_] if s > 0 else lo[ax_]; return p

spring = any(n.startswith("spring_F7556") for n in parts)
TXT = dict(
    battery_4S="4S バッテリ 72x34x27 (縦置き)",
    MKS_ESP32_FOC_0="MKS ESP32 FOC V1.0 下段\nモータ端子は右, エンコーダは後ろ",
    MKS_ESP32_FOC_1="MKS ESP32 FOC V1.0 中段\nモータ端子は左, エンコーダは前",
    PWR_IO_board="統合基板 v0.7\nMKS と同じ外形と取付穴",
    RPi4_board="Raspberry Pi 4\n棚の上, USB と LAN が前",
    Pi_shelf="Pi 4 の棚 (3D プリント)\n側壁の受け 4 つに M2.5 で",
    IB_bracket_0="統合基板の押さえ (右後ろ)",
    IB_bracket_1="統合基板の押さえ x4 (3D プリント)\n統合基板の 4 隅から側壁の受けへ",
    ribbon_40P="40 ピンのリボン線\n棚の穴を通って J10 へ",
    IB_J10_IDC_2x20="J10 2x20 箱型ヘッダ\n(リボン線を挿す)",
    IB_XT60="XT60 (バッテリ入力)\n右の側面へ差す",
    IB_J2_VH_R="J2 VH: 右脚 MKS (下段) への電源",
    IB_J3_VH_L="J3 VH: 左脚 MKS (中段) への電源",
    IB_IMU_qwiic="IMU (Qwiic モジュール)",
    USB_plug_A_to_MKS1="L 型 USB-A x2 (Pi 4 の USB 2.0 の\n上下 2 段の口。バッテリの通り道の外)",
    USB_plug_A_to_MKS0="L 型 USB-A (Pi 4 の USB 2.0 上の口)",
    USB_plug_B_MKS1="L 型 USB-B (中段 MKS)",
    USB_plug_B_MKS0="L 型 USB-B (下段 MKS)",
    cable_USB_MKS1="USB の線: Pi 4 → 中段 MKS\n(右の壁ぞい)",
    cable_USB_MKS0="USB の線: Pi 4 → 下段 MKS\n(左の壁ぞい)",
    standoff_M25x20_02="M2.5 スペーサ 20 mm",
    act_shell_ring_cap_R="5010 + 5:1 アクチュエータ x2",
    FP_board="顔パネル基板 (仮の形, あとで設計)",
    FP_LED_matrix_8x8="8x8 マトリクス LED 32x32\n(前壁の窓から外面とツライチ)",
    SW_power_button="後壁の押しボタン x2 (PS1024, φ7.2)\n左が電源 (J12), 右がキャリブ (J13)",
    SW_cal_button="キャリブのボタン (J13)",
    ESTOP_head="緊急停止 (手持ち, 蓋の φ16.4 の穴)\n形は仮。J14 へ",
    ESTOP_body="緊急停止の胴 (蓋の下 34.5 まで)",
    IB_J14_PH2="J14 PH 2P: 緊急停止",
    IB_J12_PH2="J12, J13 PH 2P: 押しボタン",
    spring_F7556_R="F7556 ばね (ばね版)",
)
SHOW = dict(iso=["battery_4S", "MKS_ESP32_FOC_0", "MKS_ESP32_FOC_1", "PWR_IO_board", "RPi4_board", "Pi_shelf", "ribbon_40P",
                 "act_shell_ring_cap_R", "IB_XT60", "cable_USB_MKS1", "USB_plug_B_MKS1", "FP_LED_matrix_8x8", "ESTOP_head", "SW_power_button", "spring_F7556_R"],
            top=["RPi4_board", "Pi_shelf", "IB_bracket_0", "battery_4S", "act_shell_ring_cap_R", "FP_board", "spring_F7556_R", "IB_XT60",
                 "cable_USB_MKS0", "cable_USB_MKS1", "USB_plug_A_to_MKS1", "ribbon_40P", "ESTOP_head", "SW_power_button"],
            side=["MKS_ESP32_FOC_0", "MKS_ESP32_FOC_1", "PWR_IO_board", "RPi4_board", "Pi_shelf", "IB_bracket_1", "standoff_M25x20_02",
                  "battery_4S", "act_shell_ring_cap_R", "FP_board", "cable_USB_MKS1", "USB_plug_B_MKS1", "spring_F7556_R", "ESTOP_body", "SW_power_button"],
            rear=["SW_power_button", "SW_cal_button", "ESTOP_head"],
            stack=["MKS_ESP32_FOC_0", "MKS_ESP32_FOC_1", "PWR_IO_board", "RPi4_board", "Pi_shelf", "IB_bracket_1", "ribbon_40P", "IB_J10_IDC_2x20",
                   "IB_J2_VH_R", "IB_J3_VH_L", "USB_plug_B_MKS0", "USB_plug_B_MKS1", "act_shell_ring_cap_R"])
def anchor(nm, view):
    if view == "top": return face(nm, 2, 1)
    if view == "side":
        if nm.startswith(("MKS", "PWR")): p = face(nm, 1, -1); p[0] = bb(nm)[1][0] - 12; return p
        if nm.startswith("cable_"): return np.array([bb(nm)[1][0] - 2.25, bb(nm)[0][1], 0.0])
        return face(nm, 1, -1)
    if view == "rear": return face(nm, 0, -1)
    if view in ("front", "stack"):
        if nm.startswith(("MKS", "PWR")): p = face(nm, 0, 1); p[1] = bb(nm)[0][1] + 4; return p
        if nm.startswith("act_"): return np.array([bb(nm)[1][0], -40.0, 40.0])
        return face(nm, 0, 1)
    if view == "top" and nm.startswith("cable_"):
        lo, hi = bb(nm); return np.array([hi[0] - 2.25, (lo[1] + hi[1]) / 2 + (20 if lo[1] > -5 else -20), hi[2]])
    if view == "iso":
        if nm.startswith(("MKS", "PWR", "battery")): p = face(nm, 1, -1); p[0] = bb(nm)[1][0] - 10; return p
        if nm.startswith("cable_"): lo, hi = bb(nm); return np.array([hi[0] - 2.25, lo[1] + 2.25, 0.0])
        if nm.startswith("FP_"): return face(nm, 0, 1)
        if nm.startswith("spring"): p = face(nm, 1, -1); p[2] = bb(nm)[1][2]; return p
        return face(nm, 2, 1)
def labels(view):
    L = [(P(anchor(nm, view), view), TXT[nm]) for nm in SHOW[view] if nm in parts]
    if view == "stack":
        d = elec.DIVIDER
        L.append((P([d["x"][1], 0.0, (ilo[2] + d["z_top"]) / 2], view), "バッテリの仕切り (箱と一体)"))
    return L

def place(ax, L, view, fs=10):
    """引き出し線のラベルを左右の列に並べる (重ならないように縦に送る)"""
    place.ylo, place.yhi = 1e9, -1e9
    pv = np.concatenate([np.array([P(v, view) for v in trimesh.bounds.corners(parts[n].bounds)]) for n in parts
                         if not (view == "stack" and n.startswith(("battery", "FP_")))])
    x0, x1 = pv[:, 0].min(), pv[:, 0].max(); y0, y1 = pv[:, 1].min(), pv[:, 1].max()
    gap = 0.13 * (y1 - y0)
    for side in (-1, 1):
        if view in ("rear", "stack"): sel = [(p, t) for p, t in L] if side > 0 else []     # 左側は寸法用に空ける
        else: sel = [(p, t) for p, t in L if (p[0] >= (x0 + x1) / 2) == (side > 0)]
        sel.sort(key=lambda s: -s[0][1])
        ys = []
        for p, t in sel:
            ys.append(min(p[1], ys[-1] - gap) if ys else min(p[1], y1))
        if ys and ys[-1] < y0 - 0.1 * (y1 - y0):
            sh = y0 - 0.1 * (y1 - y0) - ys[-1]; ys = [y + sh for y in ys]
        if ys: place.ylo = min(place.ylo, ys[-1] - gap / 2); place.yhi = max(place.yhi, ys[0] + gap / 2)
        for (p, t), y in zip(sel, ys):
            tx = x1 + 10 if side > 0 else x0 - 10
            ax.annotate(t, xy=p, xytext=(tx, y), ha="left" if side > 0 else "right", va="center", fontsize=fs, color="#222",
                        arrowprops=dict(arrowstyle="-", color="#1f4e8c", lw=0.8, shrinkA=2, shrinkB=0),
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9ab", lw=0.6))
            ax.plot(*p, "o", ms=3.5, color="#1f4e8c")
    return x0, x1, y0, y1

def dim(ax, p0, p1, off, text, horiz=True, fs=10):
    k = dict(color="#1f4e8c", lw=0.8)
    if horiz:
        ax.plot([p0[0], p0[0]], [p0[1], off], **k, ls=(0, (2, 2))); ax.plot([p1[0], p1[0]], [p1[1], off], **k, ls=(0, (2, 2)))
        ax.annotate("", (p0[0], off), (p1[0], off), arrowprops=dict(arrowstyle="<->", color="#1f4e8c", lw=0.8, shrinkA=0, shrinkB=0))
        ax.text((p0[0] + p1[0]) / 2, off + 2, text, ha="center", va="bottom", color="#1f4e8c", fontsize=fs)
    else:
        ax.plot([p0[0], off], [p0[1], p0[1]], **k, ls=(0, (2, 2))); ax.plot([p1[0], off], [p1[1], p1[1]], **k, ls=(0, (2, 2)))
        ax.annotate("", (off, p0[1]), (off, p1[1]), arrowprops=dict(arrowstyle="<->", color="#1f4e8c", lw=0.8, shrinkA=0, shrinkB=0))
        ax.text(off - 2, (p0[1] + p1[1]) / 2, text, ha="right", va="center", rotation=90, color="#1f4e8c", fontsize=fs)

# 空いている所 (側面図に破線で示す)
act = [n for n in parts if n.startswith("act_")]
ax_lo = min(bb(n)[0][0] for n in act); ax_hi = max(bb(n)[1][0] for n in act); act_zlo = min(bb(n)[0][2] for n in act)
stk = [n for n in parts if n.startswith(("MKS", "PWR", "RPi", "conn_", "standoff", "IB_", "Pi_shelf"))]
st_x0 = min(bb(n)[0][0] for n in stk); st_top = max(bb(n)[1][2] for n in stk)
bt_lo, bt_hi = bb("battery_4S")
FREE = [("上の空き", (st_x0, bt_hi[0]), (max(st_top, bt_hi[2]), ihi[2])),
        ("アクチュエータの下", (ax_lo, ax_hi), (ilo[2], act_zlo))]
W_in = ihi[1] - ilo[1]
free_v = [(nm, (x[1] - x[0]) * (z[1] - z[0]) * W_in / 1000) for nm, x, z in FREE]
inner_v = float(np.prod(ihi - ilo)) / 1000
def vol(n):
    m = parts[n]; return float(m.volume if m.is_watertight else m.convex_hull.volume) / 1000
el = [n for n in parts if n.startswith(("battery", "MKS", "conn_", "PWR", "RPi", "standoff", "FP_", "IB_", "Pi_shelf", "ribbon", "USB_", "cable_"))]
inside = {"電装 (バッテリ, MKS x2, 統合基板, Pi 4 と棚, スペーサ, 線, 前面パネル)": sum(vol(n) for n in el),
          "アクチュエータ (箱の中の部分)": sum(vol(n) for n in act)}
if spring: inside["ばね, 受けピン"] = sum(vol(n) for n in parts if n.startswith("spring"))

def annotate(ax, view):
    g = "#1f4e8c"
    if view == "side":
        for nm, (xa, xb), (za, zb) in FREE:
            a, b = P([xa, 0, za], view), P([xb, 0, zb], view)
            ax.add_patch(plt.Rectangle((min(a[0], b[0]), min(a[1], b[1])), abs(b[0] - a[0]), abs(b[1] - a[1]), fill=False,
                                       ec="#d08020", lw=1.2, ls=(0, (4, 3))))
            v = (xb - xa) * (zb - za) * W_in / 1000; c = (a + b) / 2
            ax.text(c[0], c[1], f"{nm}\n約 {v:.0f} cm3", ha="center", va="center", fontsize=8.5, color="#a05a00",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
        y_ = P([0, 0, bhi[2]], view)[1]
        dim(ax, (P([ilo[0], 0, 0], view)[0], y_), (P([ihi[0], 0, 0], view)[0], y_), y_ + 6, f"内寸 {ihi[0] - ilo[0]:.0f}")
    if view == "top":
        y_ = P([blo[0], 0, 0], view)[1]
        dim(ax, (P([0, ilo[1], 0], view)[0], y_), (P([0, ihi[1], 0], view)[0], y_), y_ + 8, f"内幅 {W_in:.0f}")
        f_ = P([bhi[0], 0, 0], view)
        ax.annotate("前", (f_[0], f_[1] - 3), (f_[0], f_[1] - 14), ha="center", va="top", color=g, fontsize=11, arrowprops=dict(arrowstyle="<-", color=g))
    if view in ("top", "side"):
        # v0.9: バッテリを上へ抜く通り道 (バッテリの外形から蓋まで, 何も通さない)
        B = elec.BATT; zt_ = ihi[2]
        if view == "top": a, b = P([B["x"][0], B["y"][0], 0], view), P([B["x"][1], B["y"][1], 0], view)
        else: a, b = P([B["x"][0], 0, B["z"][0]], view), P([B["x"][1], 0, zt_], view)
        ax.add_patch(plt.Rectangle((min(a[0], b[0]) - 1, min(a[1], b[1]) - 1), abs(b[0] - a[0]) + 2, abs(b[1] - a[1]) + 2, fill=False,
                                   ec="#c0392b", lw=1.4, ls=(0, (5, 3)), zorder=5))
        c = (a + b) / 2
        ax.text(c[0], P([0, 0, (B["z"][1] + zt_) / 2], view)[1] if view == "side" else c[1], "バッテリは\n上へ抜ける" + ("\n(黒い USB の線は\n右の壁ぞいで\n通り道の外。\n緊急停止は\n蓋ごと外れる)" if view == "side" else ""), ha="center",
                va="center", fontsize=8.5, color="#c0392b", weight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    if view == "rear":
        lo_ = min(P([0, blo[1], 0], view)[0], P([0, bhi[1], 0], view)[0])
        dim(ax, (lo_, P([0, 0, blo[2]], view)[1]), (lo_, P([0, 0, bhi[2]], view)[1]), lo_ - 6, f"高さ {bhi[2] - blo[2]:.0f}", horiz=False)
        y_ = P([0, 0, blo[2]], view)[1]
        dim(ax, (P([0, blo[1], 0], view)[0], y_), (P([0, bhi[1], 0], view)[0], y_), y_ - 10, f"幅 {bhi[1] - blo[1]:.0f}")
    if view == "stack":
        xs = P([0, elec.STACK_C[1] - elec.MKS_H / 2, 0], view)[0]
        xr = P([0, blo[1], 0], view)[0] - 3                  # 箱の外 (右の壁の外) に高さの目盛りを出す
        lv = [(ilo[2], "床"), (elec.Z_MKS0, "MKS 下段 (支柱 5.5)"), (elec.Z_MKS1, "MKS 中段 (スペーサ 20)"),
              (elec.Z_PWR, "統合基板 (スペーサ 20)"), (elec.Z_SHELF, "Pi 4 の棚 (側壁の受け)"), (elec.Z_PI, "Pi 4 (棚のボス 2)"),
              (elec.Z_PI + elec.PI_T + elec.PI_PORTS["usb2"]["h"], "Pi 4 の USB の上")]
        for z, t in lv:
            y_ = P([0, 0, z], view)[1]
            ax.plot([xr - 14, xr], [y_, y_], color="#a05a00", lw=0.9)
            ax.plot([xr, xs], [y_, y_], color="#a05a00", lw=0.6, ls=(0, (1, 2)), alpha=0.8)
            ax.text(xr - 16, y_, f"z {z:+.1f}  {t}", ha="right", va="center", fontsize=8.5, color="#a05a00")
        y_ = P([0, 0, ihi[2]], view)[1]
        ax.plot([xr - 14, xr], [y_, y_], color="#a05a00", lw=0.9, ls=(0, (3, 2)))
        ax.text(xr - 16, y_, f"z {ihi[2]:+.1f}  蓋の内側", ha="right", va="center", fontsize=8.5, color="#a05a00")

TITLE = dict(iso="斜めから (蓋と右の壁を外した状態)", top="上から (蓋を外した状態, 下が前)", side="右から (右の壁を外した状態, 右が前)",
             rear="後ろから (後壁の押しボタン 2 つ, 上は蓋の緊急停止。蓋は描いていない)", stack="前から (前の壁, 前面パネル, バッテリを外した状態)")
def panel(ax, view, fs=10):
    h = CAMS[view][2] / 2
    ax.imshow(imgs[view], extent=(-h, h, -h, h), interpolation="lanczos")
    x0, x1, y0, y1 = place(ax, labels(view), view, fs)
    annotate(ax, view)
    mx = 0.62 * (y1 - y0) if view != "iso" else 0.55 * (y1 - y0)
    mxl = 0.85 * (y1 - y0) if view == "stack" else (0.35 * (y1 - y0) if view == "rear" else mx)
    ax.set_xlim(x0 - mxl, x1 + mx); ax.set_ylim(min(y0, place.ylo) - 18, max(y1, place.yhi) + 16); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(TITLE[view], fontsize=13)

LEG = [("モータ端子 J4, J5", palette.ELEC["conn_motor"]), ("電源端子 J3 (VIN)", palette.ELEC["conn_power"]),
       ("USB-B (CH340 経由の UART)", palette.ELEC["conn_usb"]), ("エンコーダ XH J1, J2 (上から挿す)", palette.ELEC["conn_enc"]),
       ("MKS ESP32 FOC V1.0 (最大高さのブロック)", palette.ELEC["MKS"]), ("統合基板", palette.ELEC["PWR"]), ("XT60 (統合基板)", palette.ELEC["IB_XT60"]), ("VH と PH のコネクタ (統合基板)", palette.ELEC["IB_J"]),
       ("IMU モジュール (Qwiic)", palette.ELEC["IB_IMU"]),
       ("Raspberry Pi 4", palette.ELEC["RPi"]), ("Pi 4 の棚 (3D プリント)", palette.ELEC["Pi_shelf"]), ("40 ピンのリボン線", palette.ELEC["ribbon"]),
       ("L 型 USB プラグと線", palette.ELEC["cable_USB"]), ("M2.5 スペーサ, インサート", palette.ELEC["standoff"]), ("統合基板の押さえ", palette.ELEC["IB_bracket"]),
       ("顔パネル基板 (仮)", palette.ELEC["FP_board"]), ("4S バッテリ", palette.ELEC["battery"]),
       ("後壁の押しボタン PS1024", palette.ELEC["SW_"]), ("緊急停止の頭 (手持ち, 形は仮)", palette.ELEC["ESTOP_head"]),
       ("緊急停止の胴 (形は仮)", palette.ELEC["ESTOP_body"])]
def legend(ax):
    ax.axis("off")
    ax.legend(handles=[Patch(fc=c, ec="#555", label=t) for t, c in LEG], loc="center", fontsize=12, frameon=False, title="色の凡例",
              title_fontsize=13)

sub = f" [{LABEL}]" if LABEL else ""
for v in CAMS:
    fig, ax = plt.subplots(figsize=(12, 9)); panel(ax, v)
    ax.text(0.5, -0.01, f"Twin-Wheeled Robot {VERSION}{sub}  胴体の中の配置  寸法 mm (胴体座標: x 前, y 左, z 上)", transform=ax.transAxes,
            ha="center", va="top", fontsize=9, color="#555")
    fig.savefig(f"{VDIR}/electronics_{v}.png", dpi=130, bbox_inches="tight", pad_inches=0.25); plt.close(fig)
fig = plt.figure(figsize=(30, 17))
for k, v in enumerate(["iso", "top", "side", "rear", "stack"]):
    panel(fig.add_subplot(2, 3, k + 1), v, fs=10)
legend(fig.add_subplot(2, 3, 6))
fig.suptitle(f"Twin-Wheeled Robot {VERSION}{sub}  胴体の中の配置", fontsize=18)
plt.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{VDIR}/electronics_sheet.png", dpi=80, bbox_inches="tight", pad_inches=0.3); plt.close(fig)
rep = dict(inner_dims_mm=[float(x) for x in (ihi - ilo)], inner_volume_cm3=round(inner_v, 1),
           occupied_cm3={k: round(v, 1) for k, v in inside.items()}, free_regions_cm3={k: round(v, 1) for k, v in free_v},
           stack_z_mm=dict(floor=float(ilo[2]), MKS0=elec.Z_MKS0, MKS1=elec.Z_MKS1, PWR=elec.Z_PWR, shelf=elec.Z_SHELF, Pi4=elec.Z_PI,
                           Pi4_usb_top=elec.Z_PI + elec.PI_T + elec.PI_PORTS["usb2"]["h"]))
json.dump(rep, open(f"{VDIR}/electronics_space.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False))
