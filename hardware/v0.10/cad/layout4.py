"""
v0.4 の配置 (v0.3 の layout3 を土台に変更点だけ上書きする)。座標の考え方は layout3 と同じ (計算は F, 出力は R)。

変更点
- 出力ハブ: フランジを無くし φ30 をクランク座まで伸ばす。クランクはハブ端面の M3 インサート x4 (PCD20) に直接留める
- クランク: 両端の円 (A: r16, C: r9) を接線でつないだ外形 + 肉抜き長穴 (支給の下脚と同じ作り)
- ロッカ: 環境変数 TWR_VARIANT で 2 種類
    nospring … M3 ロッドエンド 2 個 + M3 ロッド (B, D とも M3 ボルトで支持)
    spring   … B 側は φ5 D カット軸に固定したハブ (ばねで押される側), D 側だけ M3 ロッドエンド。
                 箱の内側の B 軸にダブルトーションばね F7556 (線径 1, 内径 6) を入れる
- 股関節の AS5048: 3506 と同じ AS5048A 基板を使い, 688ZZ の抜け止めを兼ねるカバーで外側プレートに固定
- 車輪: タイヤとホイールを一体の TPU 部品に (3 本スポーク, 溝なし)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cadquery as cq
from OCP.gp import gp_Trsf
from shapely.geometry import Point, LineString, MultiPoint, Polygon
from shapely.ops import unary_union
import layout3 as L3
from layout3 import (TH_A_REF, TH_A_LIM, ref, C0, D0, W0, P1, P2, YA, WALL, Y_IN, S, Y_LEG, LAY,
                     unit_trsf, moved, motor_to_F, UNIT_MAT, BODY, BATT, MKS, MKS_HOLES, RPI, DCDC, body_inner_parts)
import actuator as ACT
import motor3506 as M3
import leglib
from linkage import A, B, AC, BD, CD, solve
from layout import plate, cyl_y, box, bar, holes, mirror_y
import elec
body_inner_parts = elec.body_inner_parts          # v0.6: 電装は elec.py (実寸の取付穴, 最大高さのブロック)

VARIANT = os.environ.get("TWR_VARIANT", "nospring")
assert VARIANT in ("nospring", "spring")
ACT.P["no_out_flange"] = True

HERE = os.path.dirname(os.path.abspath(__file__))
SPRING_STEP = os.path.join(HERE, "..", "ref", "TorsionSpring_F7556_double.step")
# F7556 (ミスミ サミニ): ばね定数 3.51 N·mm/deg, 最大使用角度 58 deg (カタログ値)
SPRING = dict(k_nmm_deg=3.51, max_deg=58.0)

# 車輪 (TPU 一体, モータ座標 M の z)。タイヤ外径 80, リム径 62 (参考画像のような薄めのタイヤ)
WHEEL = dict(r_out=40.0, r_tire_in=31.0, r_rim_in=26.5, z0=14.0, z1=33.0, round=4.0,
             hub_r=13.5, face0=28.9)     # ハブとスポークは 3506 の端面 (28.9) からタイヤの外側面 (33.0) まで。外側の面はすべてツライチ
Y_WHEEL = Y_LEG + (WHEEL["z0"] + WHEEL["z1"]) / 2


def solid_dir(r, p0, p1, y):
    """F の x-z 平面で p0 -> p1 方向の円柱 (高さ y)"""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = p1 - p0; L = float(np.linalg.norm(d)); d = d / L
    return cq.Workplane().add(cq.Solid.makeCylinder(r, L, cq.Vector(p0[0], y, p0[1]), cq.Vector(d[0], 0, d[1])))


# ---------------- TPU 一体ホイール (3 本スポーク) ----------------
def wheel_tpu():
    """タイヤ + リム + 3 本スポーク + ハブを 1 つの TPU 部品にする (溝なし)。
    外側の面は, ハブ, スポーク, リム, タイヤの側面の平らな部分がすべて z1 でツライチ"""
    w = WHEEL
    zc = cq.Workplane("XY")
    def rev(poly):
        return cq.Workplane("XZ").polyline(list(poly.exterior.coords)[:-1]).close().revolve(360, (0, 0, 0), (0, 1, 0))
    tire = Polygon([(w["r_tire_in"], w["z0"]), (w["r_out"], w["z0"]), (w["r_out"], w["z1"]), (w["r_tire_in"], w["z1"])])
    tire = tire.buffer(-w["round"], join_style=1).buffer(w["round"], join_style=1)              # 外周の肩を R4 で丸める
    tire = tire.union(Polygon([(w["r_tire_in"], w["z0"]), (w["r_tire_in"] + w["round"], w["z0"]),
                               (w["r_tire_in"] + w["round"], w["z1"]), (w["r_tire_in"], w["z1"])]))   # 内周側の角は丸めない
    rim = Polygon([(w["r_rim_in"], w["z0"] + 1.0), (w["r_tire_in"] + 0.5, w["z0"] + 1.0),
                   (w["r_tire_in"] + 0.5, w["z1"]), (w["r_rim_in"], w["z1"])])                       # リム (外側の面は z1)
    wheel = rev(tire).union(rev(rim))
    face = zc.workplane(offset=w["face0"]).circle(w["hub_r"]).extrude(w["z1"] - w["face0"])
    for k in range(3):
        an = np.radians(90 + 120 * k)
        e = np.array([np.cos(an), np.sin(an)]); n = np.array([-e[1], e[0]])
        pts = [6 * e + 6.5 * n, 28.0 * e + 4.5 * n, 28.0 * e - 4.5 * n, 6 * e - 6.5 * n]
        # スポークはリムの奥 (z0+1) まで深さを持たせて TPU でもたわみにくくする。ベルの逃げ (r<20.6) で内側は face0 まで削られる
        face = face.union(zc.workplane(offset=w["z0"] + 1.0).polyline([tuple(p) for p in pts]).close().extrude(w["z1"] - w["z0"] - 1.0))
    wheel = wheel.union(face)
    wheel = wheel.cut(zc.workplane(offset=w["z0"] - 1).circle(20.6).extrude(w["face0"] - w["z0"] + 1))   # 3506 のベル (r20) の逃げ
    wheel = wheel.cut(zc.circle(3.0).extrude(60))                                                        # 中心穴
    for (x, y) in [(10, 0), (-10, 0), (0, 10), (0, -10)]:                                                # ロータ端面の M2 x4 (PCD20)
        wheel = wheel.cut(zc.workplane(offset=w["face0"]).center(x, y).circle(1.1).extrude(10))
        wheel = wheel.cut(zc.workplane(offset=w["z1"] - 1.8).center(x, y).circle(2.2).extrude(10))       # ねじ頭の座ぐり (頭が面から出ない)
    return wheel


def lower_leg_parts():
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
    out.append(("wheel_tpu", motor_to_F(wheel_tpu()), "tpu", "wheel"))
    return out


# ---------------- M3 ロッドエンド (汎用形状: 目玉 φ10 x 4.5, 玉 φ7.2 x 5.5, 首 φ6, 中心から端まで 15) ----------------
def rod_end(center, toward, y0, y1):
    yc = (y0 + y1) / 2
    eye = cyl_y(*center, 5.0, yc - 2.25, yc + 2.25)
    ball = cyl_y(*center, 3.6, yc - 2.75, yc + 2.75)
    e = (np.asarray(toward) - center); e /= np.linalg.norm(e)
    neck = solid_dir(3.0, center + 4.0 * e, center + 15.0 * e, yc)
    return eye.union(ball).union(neck).cut(cyl_y(*center, 1.6, y0 - 1, y1 + 1))


def upper_leg_parts():
    y0, y1 = LAY["link"]; yc = (y0 + y1) / 2
    o0, o1 = LAY["outer"]
    out = []
    # ---- クランク AC ----
    e = (C0 - A) / AC
    cr = MultiPoint([*Point(*A).buffer(16.0, resolution=64).exterior.coords, *Point(*C0).buffer(9.0, resolution=48).exterior.coords]).convex_hull
    slot = LineString([tuple(A + 22.0 * e), tuple(A + 41.0 * e)]).buffer(3.0, resolution=24)
    hl = [(A, 4.1), (C0, 3.0)]
    for k in range(4):   # ハブ端面の M3 インサートに合わせる (基準姿勢で -45 + 90k deg)
        an = TH_A_REF + np.radians(90 * k)
        hl.append((A + ACT.P["crank_pcd"] / 2 * np.array([np.cos(an), np.sin(an)]), 1.7))
    out.append(("crank", plate(holes(cr.difference(slot), hl), y0, y1), "print", "crank"))

    # ---- ロッカ BD ----
    eBD = (D0 - B) / BD
    out.append(("rod_end_D", rod_end(D0, B, y0, y1), "rodend", "rocker"))
    out.append(("bolt_D_M3", cyl_y(*D0, 1.5, Y_LEG - 9.5, y1 + 0.5).union(cyl_y(*D0, 2.75, y1 + 0.5, y1 + 2.5)), "steel", "rocker"))
    if VARIANT == "nospring":
        out.append(("rod_end_B", rod_end(B, D0, y0, y1), "rodend", "rocker"))
        out.append(("rod_M3", solid_dir(1.5, B + 15.0 * eBD, D0 - 15.0 * eBD, yc), "steel", "rocker"))
        # B: M3 ボルト (側壁のインサート -> 外側プレート), 下脚の層を越えるスペーサ
        out.append(("bolt_B_M3", cyl_y(*B, 1.5, S - ACT.P["insert"]["depth"], o1).union(cyl_y(*B, 2.75, o1, o1 + 2.0)), "steel", "side"))   # M3x35
        out.append(("spacer_B", cyl_y(*B, 3.0, S, yc - 2.75).cut(cyl_y(*B, 1.6, S, yc - 2.75))
                    .union(cyl_y(*B, 3.0, yc + 2.75, o0).cut(cyl_y(*B, 1.6, yc + 2.75, o0))), "print", "side"))
    else:
        # B 側: φ5 D カット軸に固定したハブ (ここをばねが押す)。ロッドはハブの首にねじ込む
        hub = MultiPoint([*Point(*B).buffer(7.0, resolution=48).exterior.coords,
                          *Point(*(B + 15.0 * eBD)).buffer(4.0, resolution=32).exterior.coords]).convex_hull
        # v0.7: 板厚 5.5 ではインサートが入らないので, 首に M3 ナット (対辺 5.5, 厚さ 2.4) を横から落とすナットトラップ
        nB = np.array([-eBD[1], eBD[0]])
        c_nut = B + 11.0 * eBD
        trap = Polygon([tuple(c_nut + a * 1.3 * eBD + b * 3.25 * nB) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        rod_hole = LineString([tuple(B + 9.5 * eBD), tuple(B + 20.0 * eBD)]).buffer(1.7, cap_style=2)
        out.append(("rocker_hub_B", plate(holes(hub.difference(trap).difference(rod_hole), [(B, 2.5)]), y0, y1), "print", "rocker"))
        out.append(("rod_M3", solid_dir(1.5, B + 10.0 * eBD, D0 - 15.0 * eBD, yc), "steel", "rocker"))
        out.append(("shaft_B5", cyl_y(*B, 2.5, SPR["y_c"] - 8.5, o1), "steel", "rocker"))
        out += spring_parts()

    # ---- 外側プレート (A, B, P1, P2) ----
    op = MultiPoint([tuple(A), tuple(B), tuple(P1), tuple(P2)]).convex_hull
    op = unary_union([op, Point(*A).buffer(17.0), Point(*B).buffer(9.0), Point(*P1).buffer(6.0), Point(*P2).buffer(6.0)]).convex_hull
    hb = 1.7 if VARIANT == "nospring" else 5.5          # B: M3 ボルト穴 / 685ZZ 座
    hl = [(A, 8.0), (B, hb), (P1, 1.7), (P2, 1.7), ((A + B) / 2 + np.array([-5, 5]), 12.0)]
    for pt in ENC_SCREWS:
        hl.append((pt, 1.6))                            # エンコーダカバーの M2 インサート
    out.append(("outer_plate", plate(holes(op, hl), o0, o1), "print", "side"))
    I2 = ACT.INS2
    for k, pt in enumerate(ENC_SCREWS):                 # v0.9: エンコーダカバーを留める M2 インサート (外面から)
        out.append((f"ins_M2_enc_{k}", cyl_y(*pt, I2["od"] / 2, o1 - I2["L"], o1).cut(cyl_y(*pt, I2["id"] / 2, o1 - I2["L"] - 1, o1 + 1)), "insert2", "side"))
    # v0.7: アクチュエータの取付フランジを留める M3x8 ボタンヘッド (頭 φ5.7 x 1.65) を外から。頭が脚に当たらないかの確認用
    for k in range(4):
        an = np.radians(90 * k); pt = A + 33.0 * np.array([np.cos(an), np.sin(an)])
        out.append((f"bolt_flange_M3_{k}", cyl_y(*pt, 1.5, S - 8.0, S).union(cyl_y(*pt, 2.85, S, S + 1.65)), "steel", "side"))
    for nm, pt in [("post_P1", P1), ("post_P2", P2)]:
        out.append((nm, cyl_y(*pt, 4.0, S, o0).cut(cyl_y(*pt, 1.7, S, o0)), "print", "side"))
    out += hip_encoder_parts()
    return out


# ---------------- 股関節の AS5048 (3506 と同じ基板) + カバー ----------------
ENC = dict(r=16.5, base=1.5, wall_h=4.5, wall_t=2.5, bore=6.6, gap=1.5)
ENC_SCREWS = [A + 15.2 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) for a in (0, 120, 240)]


def hip_encoder_parts():
    o1 = LAY["outer"][1]
    tip = o1 - 0.5                                   # スタブ軸の先端 (磁石の面)
    y_chip = tip + ENC["gap"]                        # チップ面
    y_ref = y_chip + 5.62                            # 基板モデル (モータ座標) の z=0 に当たる y
    t = gp_Trsf()
    t.SetValues(1.0, 0.0, 0.0, A[0],
                0.0, 0.0, -1.0, y_ref,
                0.0, 1.0, 0.0, A[1])
    board = moved(M3.build()["AS5048A_board"], t)
    yb0, yb1 = o1, o1 + ENC["base"]
    cap = cyl_y(*A, ENC["r"], yb0, yb1).cut(cyl_y(*A, ENC["bore"], yb0, yb1))
    cap = cap.union(cyl_y(*A, ENC["r"], yb1, yb1 + ENC["wall_h"]).cut(cyl_y(*A, ENC["r"] - ENC["wall_t"], yb1, yb1 + ENC["wall_h"])))
    y_pcb = y_ref - 4.52                             # 基板の下面 (磁石側)
    for dz in (-6.0, 6.0):                           # 基板の取付穴 (M2, 12mm 間隔)
        p = (A[0] + 0.08, A[1] + dz)
        cap = cap.union(cyl_y(*p, 2.2, yb0, y_pcb)).cut(cyl_y(*p, 0.8, yb0, y_pcb))
    for pt in ENC_SCREWS:
        cap = cap.cut(cyl_y(*pt, 1.1, yb0, yb1 + ENC["wall_h"]))
    return [("hip_encoder_cap", cap, "print", "side"), ("AS5048A_hip", board, "pcb_as5048", "side")]


# ---------------- ダブルトーションばね (ばね版のみ) ----------------
SPR = dict(y_c=Y_IN - 12.5, phi=np.radians(-30.0))      # コイル中心の y と, 中央のフックの向き (F の x-z 面の角度)


def spring_trsf(sg=1):
    """ばねの STEP (x = コイル軸, 中央のフックは +y 方向) -> F"""
    ph = SPR["phi"]
    u = np.array([np.cos(ph), np.sin(ph)])           # 中央のフックの向き
    c = np.array([np.sin(ph), -np.cos(ph)])          # (右手系にするための) z_s の写り先
    t = gp_Trsf()
    t.SetValues(0.0, u[0], c[0], B[0],
                1.0, 0.0, 0.0, SPR["y_c"],
                0.0, u[1], c[1], B[1])
    return t, u, c


def spring_parts():
    t, u, c = spring_trsf()
    spr = moved(cq.importers.importStep(SPRING_STEP).val(), t)
    yc = SPR["y_c"]
    arm = MultiPoint([*Point(*B).buffer(5.5, resolution=32).exterior.coords, *Point(*(B + 13.0 * u)).buffer(3.0, resolution=24).exterior.coords]).convex_hull
    arm = plate(holes(arm, [(B, 2.5)]), yc - 2.0, yc + 2.0)                       # 軸に固定したばねアーム (中央フックが側面を押す)
    tip_dir = -15.56 * u + 10.6 * c; tip_dir /= np.linalg.norm(tip_dir)
    stop = B + 14.0 * tip_dir + 3.0 * np.array([-tip_dir[1], tip_dir[0]]) * -1  # 両端の脚を受けるピン
    pin = cyl_y(*stop, 2.5, yc - 8.5, Y_IN)
    return [("spring_F7556", spr, "steel", "side"), ("spring_arm", arm, "print", "rocker"), ("spring_stop_pin", pin, "steel", "side")]


# ---------------- 一体型の箱 (B 軸まわりだけ版ごとに違う) ----------------
def body_box():
    b = BODY
    L, H = b["x1"] - b["x0"], b["z1"] - b["z0"]
    xc, zc = (b["x0"] + b["x1"]) / 2, (b["z0"] + b["z1"]) / 2
    tt = b["t"]
    outer = cq.Workplane("XY").box(L, 2 * S, H).translate((xc, 0, zc)).edges("|Y and <Z").fillet(b["r_v"])
    inner = cq.Workplane("XY").box(L - 2 * tt, 2 * S - 2 * tt, H - tt + 10).translate((xc, 0, b["z0"] + tt + (H - tt + 10) / 2))
    inner = inner.edges("|Y and <Z").fillet(b["r_v"] - tt)
    shell = outer.cut(inner)
    pads = cyl_y(*A, 39.5, Y_IN, S - tt)
    for pt in (P1, P2):
        pads = pads.union(cyl_y(*pt, 6.0, Y_IN - 4.0, S - tt))
    cuts = cyl_y(*A, 20.0, Y_IN - 1, S + 1)
    for k in range(4):
        an = np.radians(90 * k)
        cuts = cuts.union(cyl_y(*(A + 33.0 * np.array([np.cos(an), np.sin(an)])), 1.7, Y_IN - 1, S + 1))
    INS = ACT.P["insert"]                                              # v0.7: M3 熱圧入インサート (下穴 φ4.6, 深さ 6, ねじ逃げ φ3.2)
    def ins_y(pt, y_face, y_end):                                      # 外面 y_face から内側へ。y_end までねじ逃げ
        return cyl_y(*pt, INS["d"] / 2, y_face - INS["depth"], y_face + 1).union(cyl_y(*pt, INS["tail_d"] / 2, y_end, y_face - INS["depth"] + 0.01))
    for pt in (P1, P2):
        cuts = cuts.union(ins_y(pt, S, Y_IN - 4.0))
    cuts = cuts.union(cyl_y(-20.0, 30.0, 5.0, Y_IN - 1, S + 1))
    if VARIANT == "nospring":
        pads = pads.union(cyl_y(*B, 6.0, Y_IN - 4.0, S - tt))                               # M3 インサートのボス
        cuts = cuts.union(ins_y(B, S, Y_IN - 4.5))
    else:
        t_, u, c = spring_trsf()
        pads = pads.union(cyl_y(*B, 8.0, Y_IN - 4.0, S - tt))                               # 685ZZ のボス
        cuts = cuts.union(cyl_y(*B, 2.6, Y_IN - 5.0, S + 1)).union(cyl_y(*B, 5.5, S - 5.0, S + 1))
        tip_dir = -15.56 * u + 10.6 * c; tip_dir /= np.linalg.norm(tip_dir)
        stop = B + 14.0 * tip_dir + 3.0 * np.array([-tip_dir[1], tip_dir[0]]) * -1
        pads = pads.union(cyl_y(*stop, 5.0, Y_IN - 3.0, S - tt))                             # ばね受けピンの座
        cuts = cuts.union(cyl_y(*stop, 2.5, Y_IN - 3.0, S - 0.5))
    for sg in (1, -1):
        shell = shell.union(pads if sg > 0 else mirror_y(pads))
        shell = shell.cut(cuts if sg > 0 else mirror_y(cuts))
    zf = b["z0"] + b["t"]
    add, cut = elec.box_features_R(zf, -b["x0"] - tt, -b["x0"])      # 支柱, バッテリの仕切り, 前面パネルのボス, 前壁の窓
    shell = shell.union(elec.to_F(add)).cut(elec.to_F(cut))
    # v0.7: 蓋は四隅の M3 皿ねじで留める。箱の内側の角に吊りボス (インサート φ4.6) と 45 度の受け
    INS = ACT.P["insert"]
    z1 = b["z1"]
    lid = cq.Workplane("XY").box(L, 2 * S, b["lid_t"]).translate((xc, 0, z1 + b["lid_t"] / 2))
    lip = cq.Workplane("XY").box(L - 2 * tt - 0.4, 2 * S - 2 * tt - 0.4, 3.0).translate((xc, 0, z1 - 1.5))
    lip = lip.cut(cq.Workplane("XY").box(L - 2 * tt - 3.6, 2 * S - 2 * tt - 3.6, 3.0).translate((xc, 0, z1 - 1.5)))
    for cx, cy in lid_screw_xy():
        sx, sy = np.sign(cx - xc), np.sign(cy)
        kx, ky = cx + sx * LID["off"], cy + sy * LID["off"]                       # 内側の角
        boss = cq.Workplane("XY").workplane(offset=z1 - LID["h"]).center(cx, cy).circle(LID["r"]).extrude(LID["h"])
        boss = boss.union(cq.Workplane("XY").box(abs(kx - cx) + 0.5, abs(ky - cy) + 0.5, LID["h"])
                          .translate(((cx + kx) / 2 + sx * 0.25, (cy + ky) / 2 + sy * 0.25, z1 - LID["h"] / 2)))
        cone = cq.Workplane("XY").workplane(offset=z1 - LID["h"] - LID["r"]).center(cx, cy).circle(0.6) \
            .workplane(offset=LID["r"]).circle(LID["r"]).loft()
        boss = boss.union(cone)
        boss = boss.cut(cq.Workplane("XY").workplane(offset=z1 - INS["depth"]).center(cx, cy).circle(INS["d"] / 2).extrude(INS["depth"] + 1))
        boss = boss.cut(cq.Workplane("XY").workplane(offset=z1 - INS["depth"] - INS["tail"]).center(cx, cy).circle(INS["tail_d"] / 2).extrude(INS["tail"] + 0.01))
        shell = shell.union(boss)
        lip = lip.cut(cq.Workplane("XY").workplane(offset=z1 - 4).center(cx, cy).circle(LID["r"] + 0.4).extrude(5))
        hole = cq.Workplane("XY").workplane(offset=z1 - 1).center(cx, cy).circle(1.7).extrude(b["lid_t"] + 2)
        csk = cq.Workplane("XY").workplane(offset=z1 + b["lid_t"] - 1.5).center(cx, cy).circle(1.7) \
            .workplane(offset=1.5).circle(3.2).loft()                              # M3 皿ねじ (頭 φ6) の座ぐり
        lid = lid.cut(hole).cut(csk).cut(cq.Workplane("XY").workplane(offset=z1 + b["lid_t"]).center(cx, cy).circle(3.2).extrude(1))
    lid = lid.union(lip)
    la, lc = elec.lid_features_R()                                                # v0.10: 緊急停止の穴と下側の輪
    lid = lid.union(elec.to_F(la)).cut(elec.to_F(lc))
    return shell, lid


LID = dict(off=4.6, r=4.3, h=11.0)       # v0.7: 蓋ねじのボス (角からの距離, 半径, 高さ)


def body_insert_parts():
    """v0.9: 箱の M3 インサート (P1, P2, B 軸 (ばね無し版), 蓋の 4 隅) を部品として。F 座標, (名前, 形, 材料, リンク)"""
    I = ACT.INS3; out = []
    def ins_y(pt, sg):
        y0, y1 = sorted([sg * S, sg * (S - I["L"])])
        return cyl_y(*pt, I["od"] / 2, y0, y1).cut(cyl_y(*pt, I["id"] / 2, y0 - 1, y1 + 1))
    for side, sg in (("R", 1), ("L", -1)):
        pts = [("P1", P1), ("P2", P2)] + ([("B", B)] if VARIANT == "nospring" else [])
        for nm, pt in pts:
            out.append((f"ins_M3_{nm}_{side}", ins_y(pt, sg), "insert3", "base"))
    z1 = BODY["z1"]
    for k, (cx, cy) in enumerate(lid_screw_xy()):
        w = cq.Workplane("XY").workplane(offset=z1 - I["L"]).center(cx, cy)
        out.append((f"ins_M3_lid_{k}", w.circle(I["od"] / 2).extrude(I["L"]).cut(w.circle(I["id"] / 2).extrude(I["L"])), "insert3", "base"))
    return out


def lid_screw_xy():
    b = BODY; tt = b["t"]
    xs = (b["x0"] + tt + LID["off"], b["x1"] - tt - LID["off"])
    ys = (S - tt - LID["off"], -(S - tt - LID["off"]))
    return [(x, y) for x in xs for y in ys]
