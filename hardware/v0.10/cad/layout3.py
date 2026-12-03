"""
v0.3 の配置。計算は設計概要の図の座標 (F: x は図の右, y は図の手前, z は上) で行い,
最後に z 軸まわり 180 度回して出力座標 (R: x 前, y 左, z 上) にする (build3.py)。

支給の下脚 (BottomLegUnit_RIGHT) は F の +y 側に置く。R ではこれが右脚になる。
y の層構成 (F の +y 側, 内側から外側へ):
  箱の側壁 46..50 / 下脚 51..66 (支給の x_u = 15..0) / クランクとロッカ 66.5..72 /
  外側プレート 72.5..77.5 / AS5048 基板 79.5..81.1 (A 軸) / エンコーダカバー 66..78 と 3506 78..95 (W 軸) / タイヤ 82..104
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cadquery as cq
from OCP.gp import gp_Trsf
from shapely.geometry import Point, LineString, MultiPoint, box as sbox
from shapely.ops import unary_union
import actuator as ACT
import motor3506 as M3
import leglib
from linkage import A, B, AC, BD, CD, CW, DW, solve
from layout import plate, cyl_y, box, bar, holes, mirror_y

TH_A_REF = np.radians(-45.0)                       # q=0 (立ち姿勢)
TH_A_LIM = (np.radians(-72.0), np.radians(-5.0))   # 伸び側: トグル点の手前 / 縮み側: 下脚が B 軸に 6.5mm まで近づく所
ref = solve(TH_A_REF)
C0, D0, W0 = ref["C"], ref["D"], ref["W"]
P1 = np.array([6.0, 20.0]); P2 = np.array([-10.0, -40.0])   # 外側プレートの支柱

# ---------------- y 層 ----------------
DY_WIDE = 5.0                              # v0.6: 箱を片側 5 mm 広げる (内幅 95 -> 105)。脚とアクチュエータも一緒に外へ
YA = 4.5 + DY_WIDE                         # アクチュエータの z=0 (モータ取付面) の y
WALL = 4.0                                 # 箱の側壁 (アクチュエータの所)
Y_IN = YA + ACT.P["motor_h"] + 21.5        # 側壁の内面 = シェルのフランジ面 (cap_z1)
S = Y_IN + WALL                            # 側壁の外面
Y_LEG = S + 17.5                           # 支給の下脚の x_u=0 面 (φ6 軸の端 x_u=17 が側壁から 0.5mm 離れる)
LAY = dict(
    wall=(Y_IN, S),
    leg=(Y_LEG - 15.0, Y_LEG),
    link=(Y_LEG + 0.5, Y_LEG + 6.0),       # クランクとロッカ (φ6 軸の E 形止め輪の溝まで 6mm)
    outer=(Y_LEG + 6.5, Y_LEG + 11.5),
    sensor=(Y_LEG + 13.5, Y_LEG + 15.1),
)
ACT.derive()
ACT.P["hub_ext"] = (LAY["link"][0] - YA) - (ACT.P["cap_z1"] + 4.5 + ACT.P["out_flange_t"])
ACT.P["_stub_len"] = (LAY["outer"][1] - 0.5) - LAY["link"][0]

# 車輪 (3506 のロータに被せるハブ + TPU タイヤ, φ80 は仮定)
TIRE = dict(r_out=40.0, r_rim=30.0, z0=14.0, z1=31.4, face=2.5, bore=21.0)   # z はモータ座標 (M)
Y_WHEEL = Y_LEG + (TIRE["z0"] + TIRE["z1"]) / 2                                # タイヤ中心の y


# ---------------- 座標変換 ----------------
def unit_trsf(W, C, D, y_leg=Y_LEG):
    """支給ユニット座標 U -> F。x_u は -y 方向 (x_u=0 面が y_leg), (y_u, z_u) は脚の平面"""
    u = (C - W) / np.linalg.norm(C - W)
    n = D - W - np.dot(D - W, u) * u; n /= np.linalg.norm(n)
    t = gp_Trsf()
    t.SetValues(0.0, n[0], u[0], W[0],
                -1.0, 0.0, 0.0, y_leg,
                0.0, n[1], u[1], W[1])
    return t


def moved(shape, trsf):
    s = shape.val() if hasattr(shape, "val") else shape
    return cq.Workplane().add(cq.Shape.cast(s.wrapped.Moved(cq.Location(trsf).wrapped)))


def motor_to_F(shape, W=W0, C=C0, D=D0):
    s = shape.val() if hasattr(shape, "val") else shape
    return moved(M3.motor_to_unit(s), unit_trsf(W, C, D))


# ---------------- 支給の下脚ユニット + 3506 ----------------
UNIT_MAT = {"bottom_leg": "print", "C-B676ZZ": "steel", "C-B673ZZ": "steel", "InsertNut": "brass",
            "encoder_cover": "print", "φ6_shaft": "steel"}


def lower_leg_parts():
    """(名前, F 座標の形状, 材質, リンク)。リンクは coupler / wheel"""
    out = []
    tr = unit_trsf(W0, C0, D0)
    for n, s in leglib.load_unit():
        key = n.split(":")[0]
        mat = next(v for k, v in UNIT_MAT.items() if key.startswith(k))
        out.append((f"unit_{key.replace('φ', 'phi')}_{len(out)}", moved(s, tr), mat, "coupler"))
    m = M3.build()
    for k in ["stator", "AS5048A_board"]:
        out.append((f"m3506_{k}", motor_to_F(m[k]), f"m3506_{k}", "coupler"))
    for k in ["rotor", "shaft_35", "magnet_6x3"]:
        out.append((f"m3506_{k}", motor_to_F(m[k]), f"m3506_{k}", "wheel"))
    # 車輪ハブとタイヤ (モータ座標で作ってから移す)
    t = TIRE
    zc = cq.Workplane("XY")
    hub = zc.workplane(offset=t["z0"]).circle(t["r_rim"]).circle(t["bore"]).extrude(t["z1"] - t["face"] - t["z0"])
    face = zc.workplane(offset=t["z1"] - t["face"]).circle(t["r_rim"]).circle(6.5).extrude(t["face"])
    for (x, y) in [(10, 0), (-10, 0), (0, 10), (0, -10)]:   # ロータ端面の M2 x4 (PCD20)
        face = face.cut(zc.workplane(offset=t["z1"] - t["face"]).center(x, y).circle(1.1).extrude(t["face"]))
    hub = hub.union(face)
    hub = hub.cut(zc.workplane(offset=t["z0"]).circle(20.2).extrude(28.9 - t["z0"]))   # ロータのベル (r20) の逃げ
    tire = zc.workplane(offset=t["z0"]).circle(t["r_out"]).circle(t["r_rim"]).extrude(t["z1"] - t["z0"])
    out.append(("wheel_hub", motor_to_F(hub), "print", "wheel"))
    out.append(("tire_tpu", motor_to_F(tire), "tpu", "wheel"))
    return out


# ---------------- 上脚 (クランク, ロッカ) と外側プレート ----------------
def upper_leg_parts():
    y0, y1 = LAY["link"]
    out = []
    # クランク AC: A は出力フランジに M3 x4 (PCD28), C は支給の φ6 軸を通して M3 イモねじで固定
    cr = unary_union([Point(*A).buffer(20.0, resolution=48), bar(A, C0, 14.0), Point(*C0).buffer(9.0, resolution=32)])
    hl = [(A, 4.1), (C0, 3.0)]
    for k in range(4):
        an = TH_A_REF + np.radians(45 + 90 * k)
        hl.append((A + 14.0 * np.array([np.cos(an), np.sin(an)]), 1.7))
    out.append(("crank", plate(holes(cr, hl), y0, y1), "print", "crank"))
    # ロッカ BD: B は φ6 の D カット軸 (胴体内のねじりばねへ), D は φ3 ピンを圧入して下脚の 673ZZ へ
    rk = unary_union([bar(B, D0, 10.0), Point(*B).buffer(9.0), Point(*D0).buffer(6.0)])
    out.append(("rocker", plate(holes(rk, [(B, 3.0), (D0, 1.5)]), y0, y1), "print", "rocker"))
    out.append(("pin_D_3x16", cyl_y(*D0, 1.5, Y_LEG - 9.5, y1), "steel", "rocker"))
    # 外側プレート (A, B, P1, P2): A に 688ZZ, B に 686ZZ, AS5048 を外面に
    o0, o1 = LAY["outer"]
    op = MultiPoint([tuple(A), tuple(B), tuple(P1), tuple(P2)]).convex_hull
    op = unary_union([op, Point(*A).buffer(14.0), Point(*B).buffer(9.0), Point(*P1).buffer(6.0), Point(*P2).buffer(6.0)]).convex_hull
    op = holes(op, [(A, 8.0), (B, 6.5), (P1, 1.7), (P2, 1.7), ((A + B) / 2 + np.array([-5, 5]), 12.0)])
    out.append(("outer_plate", plate(op, o0, o1), "print", "side"))
    for nm, pt in [("post_P1", P1), ("post_P2", P2)]:
        out.append((nm, cyl_y(*pt, 4.0, S, o0).cut(cyl_y(*pt, 1.7, S, o0)), "print", "side"))
    s0, s1 = LAY["sensor"]
    out.append(("AS5048_board_hip", box(A[0] - 12.5, A[0] + 12.5, s0, s1, A[1] - 12.5, A[1] + 12.5), "pcb_as5048", "side"))
    out.append(("shaft_B_6", cyl_y(*B, 3.0, Y_IN - 16.0, o1), "steel", "side"))
    # ねじりばね (B 軸, 箱の内側) [仮形状 φ20x10]
    out.append(("torsion_spring", cyl_y(*B, 10.0, Y_IN - 15.0, Y_IN - 5.0).cut(cyl_y(*B, 7.5, Y_IN - 15.0, Y_IN - 5.0)), "steel", "side"))
    return out


# ---------------- 一体型の箱 ----------------
BODY = dict(x0=-112.0, x1=90.0, z0=-64.0, z1=54.0, t=2.5, r_v=6.0, lid_t=2.5)
BATT = dict(x=(-108.0, -81.0), y=(-17.0, 17.0), z=(-60.0, 12.0))     # 4S 72x34x27 を縦置き (72 が高さ)
MKS = dict(x=(-79.0, -10.5), y=(-27.38, 27.38), pcb_z=(-38.0, -20.0))  # 68.5 x 54.76, 2 段 (基板下面の z)
MKS_HOLES = [(MKS["x"][0] + 3.3 + dx, dy) for dx in (0.0, 61.9) for dy in (-24.1, 24.1)]
RPI = dict(x=(-108.0, -43.0), y=(-15.0, 15.0), z=(13.0, 18.0))
DCDC = dict(x=(-40.0, -10.0), y=(-10.0, 10.0), z=(13.0, 23.0))


def body_box():
    b = BODY
    L, H = b["x1"] - b["x0"], b["z1"] - b["z0"]
    xc, zc = (b["x0"] + b["x1"]) / 2, (b["z0"] + b["z1"]) / 2
    tt = b["t"]
    outer = cq.Workplane("XY").box(L, 2 * S, H).translate((xc, 0, zc)).edges("|Y and <Z").fillet(b["r_v"])
    inner = cq.Workplane("XY").box(L - 2 * tt, 2 * S - 2 * tt, H - tt + 10).translate((xc, 0, b["z0"] + tt + (H - tt + 10) / 2))
    inner = inner.edges("|Y and <Z").fillet(b["r_v"] - tt)
    shell = outer.cut(inner)                           # 上面だけ開いた一体の箱 (壁 2.5)
    # 側壁の内側に肉を足す (アクチュエータのフランジ座, B 軸の軸受ボス, 支柱の座)
    t = b["t"]
    pads = cyl_y(*A, 39.5, Y_IN, S - t)                                  # アクチュエータのフランジ座 (壁を 4mm に)
    pads = pads.union(cyl_y(*B, 11.0, Y_IN - 4.0, S - t))                # B 軸の軸受ボス
    for pt in (P1, P2):
        pads = pads.union(cyl_y(*pt, 6.0, Y_IN - 4.0, S - t))            # 外側プレートの支柱の座
    cuts = cyl_y(*A, 20.0, Y_IN - 1, S + 1)                              # 出力ハブ (φ30) の通し穴
    for k in range(4):
        an = np.radians(90 * k)
        cuts = cuts.union(cyl_y(*(A + 33.0 * np.array([np.cos(an), np.sin(an)])), 1.7, Y_IN - 1, S + 1))   # フランジの M3 (PCD66)
    cuts = cuts.union(cyl_y(*B, 3.2, Y_IN - 5.0, S + 1)).union(cyl_y(*B, 6.5, S - 5.0, S + 1))            # B 軸 + 686ZZ 座
    for pt in (P1, P2):
        cuts = cuts.union(cyl_y(*pt, 1.25, Y_IN - 5.0, S + 1))                                             # 支柱の M3 タップ下穴
    cuts = cuts.union(cyl_y(-20.0, 30.0, 5.0, Y_IN - 1, S + 1))                                            # 脚の配線穴 φ10
    for sg in (1, -1):
        shell = shell.union(pads if sg > 0 else mirror_y(pads))
        shell = shell.cut(cuts if sg > 0 else mirror_y(cuts))
    # MKS の支柱 (床から, 2 段の 1 段目まで。2 段目はスペーサで積む)
    zf = b["z0"] + b["t"]
    for (x, y) in MKS_HOLES:
        shell = shell.union(cq.Workplane("XY").workplane(offset=zf).center(x, y).circle(3.0).circle(1.25).extrude(MKS["pcb_z"][0] - zf))
    # バッテリの仕切り (MKS 側) と固定バンド用のスロット
    shell = shell.union(box(BATT["x"][1] + 0.5, BATT["x"][1] + 2.5, -20.0, 20.0, zf, -35.0))
    # 蓋 (一体の箱は上から部品を入れるので蓋だけ別部品)
    lid = cq.Workplane("XY").box(L, 2 * S, b["lid_t"]).translate((xc, 0, b["z1"] + b["lid_t"] / 2))
    lip = cq.Workplane("XY").box(L - 2 * tt - 0.4, 2 * S - 2 * tt - 0.4, 3.0).translate((xc, 0, b["z1"] - 1.5))
    lip = lip.cut(cq.Workplane("XY").box(L - 2 * tt - 3.6, 2 * S - 2 * tt - 3.6, 3.0).translate((xc, 0, b["z1"] - 1.5)))
    lid = lid.union(lip)
    return shell, lid


def body_inner_parts():
    p = []
    p.append(("battery_4S", box(*BATT["x"], *BATT["y"], *BATT["z"]), "battery"))
    for k, zp in enumerate(MKS["pcb_z"]):
        p.append((f"MKS_ESP32_FOC_{k}", box(*MKS["x"], *MKS["y"], zp - 3.4, zp + 12.5), "mks"))
    p.append(("RPi_Zero2W", box(*RPI["x"], *RPI["y"], *RPI["z"]), "rpi"))
    p.append(("DCDC_5V", box(*DCDC["x"], *DCDC["y"], *DCDC["z"]), "dcdc"))
    return p
