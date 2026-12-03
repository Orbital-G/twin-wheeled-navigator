"""
全体配置: 胴体, 左右の脚 (4節リンク + 車輪), アクチュエータ
胴体座標: x 前, y 左, z 上 [mm]。原点は設計概要の図の原点 (A, B の座標の基準)
y 方向の層構成は Y_LAYERS にまとめる
"""
import cadquery as cq
import numpy as np
from shapely.geometry import Point, LineString, MultiPoint
from shapely.ops import unary_union
import actuator as ACT
from linkage import A, B, AC, BD, CD, CW, DW, solve

TH_A_REF = np.radians(-45.0)      # 基準姿勢 (URDF の q=0)。立ち姿勢
TH_A_LIM = (np.radians(-72.0), np.radians(12.0))   # 伸び側は z≈-172 (トグル点の手前), 縮み側は z≈-88

ref = solve(TH_A_REF)
C0, D0, W0 = ref["C"], ref["D"], ref["W"]
P1 = np.array([15.0, 15.0]); P2 = np.array([-10.0, -40.0])    # 外側プレートの支柱

# ---- y 層構成 (左側。右側は鏡像) ----
YA = 4.5                                  # アクチュエータ z=0 の y
act_info = None


def layers(info):
    of = YA + info["z_out_flange_top"]     # 出力フランジ上面
    Ly = dict(side=(YA + info["z_flange_face"], YA + info["z_flange_face"] + 4.0))
    Ly["crank"] = (of, of + 5.0)
    Ly["coupler"] = (Ly["crank"][1] + 0.5, Ly["crank"][1] + 5.5)
    Ly["rocker"] = (Ly["coupler"][1] + 0.5, Ly["coupler"][1] + 5.5)
    Ly["outer"] = (Ly["rocker"][1] + 0.5, Ly["rocker"][1] + 5.5)
    Ly["sensor"] = (Ly["outer"][1] + 2.0, Ly["outer"][1] + 3.6)        # AS5048 基板 (下面にチップ)
    Ly["wheel_motor"] = (Ly["sensor"][1] + 1.5, Ly["sensor"][1] + 23.5)  # 35系 φ42x22 [仮定]
    return Ly


# ---------------- 形状ヘルパ (x-z 平面の板を y 方向に押し出す) ----------------
def poly_to_wp(poly, t):
    s = cq.Workplane("XY").polyline(list(poly.exterior.coords)[:-1]).close().extrude(t)
    for h in poly.interiors:
        s = s.cut(cq.Workplane("XY").polyline(list(h.coords)[:-1]).close().extrude(t))
    return s


def plate(poly, y0, y1):
    """x-z 平面の shapely 多角形を y0..y1 の板にする"""
    s = poly_to_wp(poly, y1 - y0)                       # XY 平面で z 方向に押し出し
    s = s.rotate((0, 0, 0), (1, 0, 0), 90)             # (x, y, t) -> (x, -t, y)
    return s.translate((0, y1, 0))


def cyl_y(x, z, r, y0, y1):
    return cq.Workplane("XZ").workplane(offset=-y1).center(x, z).circle(r).extrude(y1 - y0)


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def bar(P, Q, w):
    return LineString([tuple(P), tuple(Q)]).buffer(w / 2, resolution=24)


def holes(poly, pts_r):
    for (pt, r) in pts_r:
        poly = poly.difference(Point(*pt).buffer(r, resolution=32))
    return poly


# ---------------- 脚 (左, 基準姿勢, 胴体座標) ----------------
def leg_parts(Ly):
    parts = []
    # クランク AC: A 側は出力フランジに M3x4 で固定, C 側は 685ZZ (5x11x5)
    crank = unary_union([Point(*A).buffer(20.0, resolution=48), bar(A, C0, 14.0), Point(*C0).buffer(9.0, resolution=32)])
    hl = [(A, 4.1), (C0, 5.5)]
    for k in range(4):
        an = TH_A_REF + np.radians(45 + 90 * k)
        hl.append((A + 14.0 * np.array([np.cos(an), np.sin(an)]), 1.7))
    crank = holes(crank, hl)
    parts.append(("crank", plate(crank, *Ly["crank"]), "print", "crank"))

    # カプラ CDW: 3本の梁のトラス。C, D は φ5 ピン, W は車輪モータ支柱
    cpl = unary_union([bar(C0, D0, 12.0), bar(C0, W0, 12.0), bar(D0, W0, 12.0),
                       Point(*C0).buffer(8.0), Point(*D0).buffer(8.0), Point(*W0).buffer(11.0)])
    cpl = holes(cpl, [(C0, 2.6), (D0, 5.5), (W0, 2.2)])
    parts.append(("coupler", plate(cpl, *Ly["coupler"]), "print", "coupler"))

    # ロッカ BD: B 側は φ5 の D カット軸 (ねじりばね側), D 側は φ5 ピン
    rk = unary_union([bar(B, D0, 12.0), Point(*B).buffer(9.0), Point(*D0).buffer(8.0)])
    rk = holes(rk, [(B, 2.6), (D0, 2.6)])
    parts.append(("rocker", plate(rk, *Ly["rocker"]), "print", "rocker"))

    # ピン (C: クランク-カプラ, D: カプラ-ロッカ)
    parts.append(("pin_C", cyl_y(*C0, 2.5, Ly["crank"][0], Ly["coupler"][1]), "steel", "coupler"))
    parts.append(("pin_D", cyl_y(*D0, 2.5, Ly["coupler"][0], Ly["rocker"][1]), "steel", "rocker"))

    # 車輪モータ支柱 (カプラから外側へ) + 35系モータ + 車輪
    wm0, wm1 = Ly["wheel_motor"]
    parts.append(("wheel_standoff", cyl_y(*W0, 7.0, Ly["coupler"][1], wm0), "print", "coupler"))
    parts.append(("wheel_motor_stator", cyl_y(*W0, 12.0, wm0, wm0 + 4.0).union(cyl_y(*W0, 2.5, wm0, wm1)), "wheel_stator", "coupler"))
    rotor = cyl_y(*W0, 21.0, wm0 + 2.0, wm1).cut(cyl_y(*W0, 19.0, wm0 + 2.0, wm1 - 1.5)).cut(cyl_y(*W0, 2.7, wm0, wm1))
    parts.append(("wheel_motor_rotor", rotor, "wheel_rotor", "wheel"))
    h0, h1 = wm0 + 2.0, wm1 + 2.0          # ハブはロータに被せ, 外側の端面でロータ面にねじ止め
    yc = (h0 + h1) / 2
    hub = cyl_y(*W0, 30.0, h0, h1).cut(cyl_y(*W0, 21.2, h0, wm1)).cut(cyl_y(*W0, 3.0, wm1, h1))
    tire = cyl_y(*W0, 40.0, h0, h1).cut(cyl_y(*W0, 30.0, h0, h1))
    parts.append(("wheel_hub", hub, "print", "wheel"))
    parts.append(("tire_tpu", tire, "tpu", "wheel"))
    return parts, yc


# ---------------- 胴体 ----------------
BODY = dict(x0=-62.0, x1=90.0, z0=-70.0, z1=54.0, cover_t=2.0, r=10.0)


def body_parts(Ly):
    b = BODY
    parts = []
    y_in, y_out = Ly["side"]
    # 側板 (左)
    from shapely.geometry import box as sbox
    sp = sbox(b["x0"], b["z0"], b["x1"], b["z1"]).buffer(-b["r"]).buffer(b["r"])
    sp = holes(sp, [(A, 20.0), (B, 5.5), (P1, 1.7), (P2, 1.7)])
    for k in range(4):
        an = np.radians(90 * k)
        sp = holes(sp, [(A + 33.0 * np.array([np.cos(an), np.sin(an)]), 1.7)])
    parts.append(("side_plate", plate(sp, y_in, y_out), "print", "side"))
    # 外側プレート (A, B, P1, P2 を結ぶ) + 支柱
    o0, o1 = Ly["outer"]
    hull = MultiPoint([tuple(A), tuple(B), tuple(P1), tuple(P2)]).convex_hull
    op = unary_union([hull, Point(*A).buffer(14.0), Point(*B).buffer(9.0), Point(*P1).buffer(6.0), Point(*P2).buffer(6.0)])
    op = op.convex_hull
    op = holes(op, [(A, 8.0), (B, 5.5), (P1, 1.7), (P2, 1.7)])         # A: 688ZZ (8x16x5), B: 685ZZ
    op = holes(op, [((A + B) / 2 + np.array([-5, 5]), 12.0)])            # 肉抜き
    parts.append(("outer_plate", plate(op, o0, o1), "print", "side"))
    for nm, pt in [("post_P1", P1), ("post_P2", P2)]:
        parts.append((nm, cyl_y(*pt, 4.0, y_out, o0).cut(cyl_y(*pt, 1.7, y_out, o0)), "print", "side"))
    # AS5048 基板 (外側プレートの外面, 磁石と同軸)
    s0, s1 = Ly["sensor"]
    parts.append(("AS5048_board", box(A[0] - 12.5, A[0] + 12.5, s0, s1, A[1] - 12.5, A[1] + 12.5), "pcb_as5048", "side"))
    # ねじりばね (B 軸, 胴体の内側) [仮形状 φ20x10]
    parts.append(("torsion_spring", cyl_y(*B, 10.0, y_in - 11.0, y_in - 1.0).cut(cyl_y(*B, 7.5, y_in - 11.0, y_in - 1.0)), "steel", "side"))
    parts.append(("shaft_B", cyl_y(*B, 2.5, y_in - 12.0, o1), "steel", "side"))
    return parts


def body_center_parts(Ly):
    b = BODY
    t = b["cover_t"]
    y_in = Ly["side"][0]
    parts = []
    for nm, s in [("cover_top", box(b["x0"], b["x1"], -y_in, y_in, b["z1"] - t, b["z1"])),
                  ("cover_bottom", box(b["x0"], b["x1"], -y_in, y_in, b["z0"], b["z0"] + t)),
                  ("cover_front", box(b["x1"] - t, b["x1"], -y_in, y_in, b["z0"] + t, b["z1"] - t)),
                  ("cover_rear", box(b["x0"], b["x0"] + t, -y_in, y_in, b["z0"] + t, b["z1"] - t))]:
        parts.append((nm, s, "print_thin"))
    zb = b["z0"] + t
    # 3S 2200mAh 級 (106x34x25) [仮定]
    parts.append(("battery_3S", box(-48.0, 58.0, -17.0, 17.0, zb + 1.0, zb + 26.0), "battery"))
    # MKS ESP32 FOC V1.0 x2 (68.5x54.76, 部品上側 12.5, 裏 3.4)
    for k, zp in enumerate([-30.0, -10.0]):
        parts.append((f"MKS_ESP32_FOC_{k}", box(-56.0, 12.5, -27.38, 27.38, zp - 3.4, zp + 12.5), "mks"))
    # Raspberry Pi Zero 2 W (65x30x5)
    parts.append(("RPi_Zero2W", box(-52.0, 13.0, -15.0, 15.0, 10.0, 15.0), "rpi"))
    parts.append(("DCDC_5V", box(-52.0, -22.0, 18.0, 38.0, 10.0, 20.0), "dcdc"))
    return parts


def mirror_y(s):
    return s.mirror("XZ")
