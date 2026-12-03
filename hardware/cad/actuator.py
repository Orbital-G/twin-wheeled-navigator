"""
5010 一体型 5:1 遊星減速アクチュエータ (アクチュエータ座標: z = 軸方向, z=0 はモータ底面の取付面, +z が出力側)
寸法は mm。部品は (名前, cq.Solid, 材質キー) のリストで返す。
"""
import os
import cadquery as cq
import numpy as np
from shapely.geometry import Polygon
import gears as G

# ---------------- 寸法 (ここを変えれば全体が追従する) ----------------
P = dict(
    motor_step=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref", "BLDC5010.step"),
    motor_step_mount_z=2.0,  # STEP 内の取付面 (底面ディスク下面) の z。ここを z=0 に合わせる
    motor_h=20.0,          # 取付面からロータ上面 (φ18 ボス面) まで (BLDC5010.step から計測)
    shaft_top=22.0,        # 軸先端 (ロータ上面から 2mm 突き出し)
    rotor_d=49.75,         # ロータ外径 (前回 STEP から計測)
    stator_base_d=24.9,    # 底面ディスク径 (STEP から計測)
    shaft_d=4.0,
    base_holes=[(8, 0), (-8, 0), (0, 9.5), (0, -9.5)],   # 底面 M3 (16mm と 19mm の十字)
    rotor_pcd=12.0,        # ロータ上面 M3 x4
    back_t=3.0,            # 後ろ板の厚さ
    bay_id=53.0,           # モータ室の内径 (ロータとのすきま 1.6mm)
    shell_od=66.0,         # シェル外径
    joint_bolt_r=29.75,    # 後ろカップとリングキャップを留める M3 の位置
    face=8.0,              # 歯幅
    bearing=dict(name="6706ZZ", id=30.0, od=37.0, w=4.0),   # 出力軸受 (61706)
    # ring_z0, ring_z1, gear_z0, bearing z0, cap_z1 は derive() で motor_h から決める
    flange_od=74.0, flange_t=3.5, flange_pcd=66.0,   # 側板への取付フランジ (M3 x4)
    hub_d=30.0,
    out_flange_d=36.0, out_flange_t=3.0, out_pcd=28.0,  # クランクを留める出力フランジ (M3 x4)
    stub_d=8.0,            # 出力スタブ軸 (外側プレートの 688ZZ で支持)
    crank_pcd=20.0,        # v0.4: クランク固定ねじ (ハブ端面の M3 インサート) のピッチ円
    magnet=dict(d=6.0, h=2.5),   # AS5048 用 φ6 径方向着磁
    # v0.7: M3 の受け側は全部 熱圧入インサート (下穴 φ4.6)。インサート長さ 5.7 以下を想定して深さ 6, その先に φ3.2 のねじ逃げ 2
    insert=dict(d=4.6, depth=6.0, tail_d=3.2, tail=2.0),
    lug_r=4.2,             # v0.7: 後ろカップとリングキャップを留めるインサートのための外側の耳 (半径)
    flange_lug_r=3.9,      # v0.7: 取付フランジのインサートのための耳 (フランジの裏)
)


def cyl(r, z0, z1, x=0.0, y=0.0):
    return cq.Workplane("XY").workplane(offset=z0).center(x, y).circle(r).extrude(z1 - z0)


def ring_bolts(r, d, z0, z1, n=4, phase=45.0):
    w = None
    for k in range(n):
        a = np.radians(phase + 360.0 * k / n)
        c = cyl(d / 2, z0, z1, r * np.cos(a), r * np.sin(a))
        w = c if w is None else w.union(c)
    return w


INS3 = dict(od=4.5, id=3.1, L=5.7)       # v0.9: M3 インサートの形 (表示と質量用)。下穴 φ4.6 x 6 より少し細く短い
INS25 = dict(od=3.1, id=2.6, L=4.0)      # M2.5 (下穴 φ3.2 x 5)
INS2 = dict(od=3.1, id=2.1, L=4.0)       # M2 (下穴 φ3.2)


def insert_holes(r, z_face, sgn, n=4, phase=45.0, p=None):
    """M3 熱圧入インサートの穴 (半径 r の円周上に n 個)。z_face の面から sgn 方向 (+1 / -1) に掘る"""
    p = p or P
    ins = p["insert"]
    za, zb = sorted([z_face - sgn * 0.5, z_face + sgn * ins["depth"]])
    h = ring_bolts(r, ins["d"], za, zb, n, phase)
    za, zb = sorted([z_face + sgn * ins["depth"], z_face + sgn * (ins["depth"] + ins["tail"])])
    return h.union(ring_bolts(r, ins["tail_d"], za, zb, n, phase))


def poly_solid(poly, z0, z1):
    def wire(coords):
        return cq.Workplane("XY").workplane(offset=z0).polyline(list(coords)[:-1]).close().extrude(z1 - z0)
    s = wire(poly.exterior.coords)
    for h in poly.interiors:
        s = s.cut(wire(h.coords))
    return s


def hexagon(af, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).polygon(6, af / np.cos(np.pi / 6)).extrude(z1 - z0)


def derive(p=P):
    h = p["motor_h"]
    p["ring_z0"] = h + 3.0          # モータ室の端 = リング部の始まり
    p["ring_z1"] = h + 12.0
    p["gear_z0"] = h + 3.5
    p["bearing"]["z0"] = h + 16.0
    p["cap_z1"] = h + 21.5          # シェルの出力側端面 = 側板の内面
    return p


def load_motor(p=P):
    """BLDC5010.step を読み, 取付面を z=0 にして (固定子, ロータ) を返す"""
    s = cq.importers.importStep(p["motor_step"])
    sols = sorted(s.solids().vals(), key=lambda v: v.BoundingBox().zmin)   # 固定子は z=0 から, ロータは z=10 から
    st, ro = [cq.Workplane("XY").add(v.translate(cq.Vector(0, 0, -p["motor_step_mount_z"]))) for v in sols]
    return st, ro


def build(gear_profiles=None):
    p = derive(P)
    gp = gear_profiles or G.make_all(ring_od=p["shell_od"])
    a = gp["a"]
    parts = []
    z_top = p["motor_h"]

    # ---- 5010 (支給の STEP をそのまま使う) ----
    stator, rotor = load_motor(p)
    parts += [("motor5010_stator", stator, "motor_stator"), ("motor5010_rotor", rotor, "motor_rotor")]

    # ---- シェル (後ろカップ: 後ろ板とモータ室) ----
    bt = p["back_t"]
    cup = cyl(p["shell_od"] / 2, -bt, p["ring_z0"]).cut(cyl(p["bay_id"] / 2, 0, p["ring_z0"]))
    cup = cup.cut(cyl(6.0, -bt, 0))                                    # 軸とサークリップ逃げ φ12
    for (x, y) in p["base_holes"]:
        cup = cup.cut(cyl(1.7, -bt, 0, x, y))                          # M3 で 5010 を固定
    cup = cup.cut(cyl(4.0, -bt, 0, 14 * np.cos(np.radians(135)), 14 * np.sin(np.radians(135))))  # 動力線の穴 φ8
    cup = cup.union(ring_bolts(p["joint_bolt_r"], 2 * p["lug_r"], -bt, p["ring_z0"]))      # v0.7: インサートの肉厚をとる耳
    cup = cup.cut(cyl(p["bay_id"] / 2, 0, p["ring_z0"]))
    cup = cup.cut(ring_bolts(p["joint_bolt_r"], 3.4, -bt, p["ring_z0"]))
    parts.append(("shell_back_cup", cup, "print"))

    # ---- シェル (リングキャップ: 内歯 + 軸受座 + 取付フランジ) ----
    ring2d = gp["ring"]
    capz0, capz1 = p["ring_z0"], p["cap_z1"]
    ringpart = poly_solid(ring2d, p["ring_z0"], p["ring_z1"])
    b = p["bearing"]
    upper = cyl(p["shell_od"] / 2, p["ring_z1"], capz1).cut(cyl(b["od"] / 2 + 3.0, p["ring_z1"], b["z0"]))  # キャリア上板の逃げ
    upper = upper.cut(cyl(b["od"] / 2, b["z0"], b["z0"] + b["w"]))     # 軸受座
    upper = upper.cut(cyl(b["od"] / 2 - 2.0, b["z0"] + b["w"], capz1))  # 外輪の抜け止めリップ
    flange = cyl(p["flange_od"] / 2, capz1 - p["flange_t"], capz1).cut(cyl(p["shell_od"] / 2 - 1, capz1 - p["flange_t"], capz1))
    cap = ringpart.union(upper).union(flange)
    cap = cap.union(ring_bolts(p["joint_bolt_r"], 2 * p["lug_r"], p["ring_z0"], capz1 - p["flange_t"]))       # v0.7: 耳
    cap = cap.union(ring_bolts(p["flange_pcd"] / 2, 2 * p["flange_lug_r"], capz1 - 8.5, capz1, phase=0))     # v0.7: フランジ裏の耳
    cap = cap.cut(cyl(b["od"] / 2 + 3.0, p["ring_z1"], b["z0"])).cut(cyl(b["od"] / 2, b["z0"], b["z0"] + b["w"]))
    cap = cap.cut(cyl(b["od"] / 2 - 2.0, b["z0"] + b["w"], capz1))
    cap = cap.cut(insert_holes(p["joint_bolt_r"], p["ring_z0"], +1, p=p))                     # v0.7: 後ろカップからの M3 を受けるインサート
    cap = cap.cut(insert_holes(p["flange_pcd"] / 2, capz1, -1, phase=0, p=p))                 # v0.7: 箱の外から通す M3 を受けるインサート
    parts.append(("shell_ring_cap", cap, "print"))

    # ---- 太陽ギア + ロータアダプタ ----
    g0, g1 = p["gear_z0"], p["gear_z0"] + p["face"]
    adapter = cyl(11.0, z_top, z_top + 2.0).union(hexagon(6.0, z_top + 2.0, g1))
    adapter = adapter.cut(cyl(2.25, z_top, g1))                       # 軸が上に出ていた場合の逃げ φ4.5
    adapter = adapter.cut(ring_bolts(p["rotor_pcd"] / 2, 3.4, z_top, z_top + 2.0, phase=0))  # M3 皿ねじでロータへ
    sun = poly_solid(gp["sun"], g0, g1).cut(hexagon(6.15, g0, g1))
    parts += [("sun_adapter", adapter, "print_rotor"), ("sun_12T", sun, "print_rotor")]

    # ---- 遊星 x3 (683ZZ を2個ずつ) ----
    for k in range(3):
        ang = 120.0 * k
        pl = poly_solid(gp["planet"], g0, g1).cut(cyl(3.5, g0, g1))
        pl = pl.rotate((0, 0, 0), (0, 0, 1), -ang * 48 / 18).translate((0, a, 0)).rotate((0, 0, 0), (0, 0, 1), ang)
        parts.append((f"planet_18T_{k}", pl, "print_out"))

    # ---- キャリア (下板+柱 と 上板+出力ハブ の2部品) ----
    lo = cyl(20.0, z_top + 1.0, g0 - 0.3).cut(cyl(12.0, z_top + 1.0, g0 - 0.3))
    posts = None
    for k in range(3):
        an = np.radians(90 + 60 + 120 * k)
        c = cyl(3.0, z_top + 1.0, g1 + 0.3, 15.5 * np.cos(an), 15.5 * np.sin(an))
        posts = c if posts is None else posts.union(c)
    lo = lo.union(posts)
    up_z0 = g1 + 0.3
    hub_top = capz1 + 4.5 + p.get("hub_ext", 0.0)   # hub_ext: 下脚の層を越えるための出力ハブ延長
    up = cyl(20.0, up_z0, up_z0 + 3.0).union(cyl(p["hub_d"] / 2, up_z0, hub_top))
    of_z0 = hub_top
    of_z1 = of_z0 + p["out_flange_t"]
    if p.get("no_out_flange", False):
        # v0.4: 出力フランジを無くし, φ30 のハブをクランク座までまっすぐ伸ばす (軸受を先端から通せる)。
        # クランクはハブ端面の M3 インサート x4 (PCD20) に直接留める
        up = up.union(cyl(p["hub_d"] / 2, of_z0, of_z1))
        up = up.cut(insert_holes(p["crank_pcd"] / 2, of_z1, -1, p=p))          # M3 熱圧入インサート (v0.7: 下穴 φ4.6)
    else:
        outfl = cyl(p["out_flange_d"] / 2, of_z0, of_z1).cut(ring_bolts(p["out_pcd"] / 2, 2.6, of_z0, of_z1))
        up = up.union(outfl)
    up = up.cut(cyl(p["stub_d"] / 2, of_z0 - 6.0, of_z1))          # スタブ軸の圧入穴 (接着またはピン止め)
    for k in range(3):   # 遊星ピン φ3
        an = np.radians(90 + 120 * k)
        pin = cyl(1.5, z_top + 1.0, up_z0 + 3.0, a * np.cos(an), a * np.sin(an))
        lo = lo.cut(pin); up = up.cut(pin)
        parts.append((f"planet_pin_{k}", pin, "steel_out"))
    for k in range(3):   # 下板と上板を留める M2.5
        an = np.radians(90 + 60 + 120 * k)
        h = cyl(1.1, z_top + 1.0, up_z0 + 3.0, 15.5 * np.cos(an), 15.5 * np.sin(an))
        lo = lo.cut(h); up = up.cut(h)
    parts += [("carrier_lower", lo, "print_out"), ("carrier_upper_output", up, "print_out")]

    # ---- 出力スタブ軸 (金属) + 磁石 ----
    stub_len = P["_stub_len"]
    stub = cyl(p["stub_d"] / 2, of_z0 - 6.0, of_z1 + stub_len)   # 6mm はハブに埋め込み
    mg = p["magnet"]
    tip = of_z1 + stub_len
    stub = stub.cut(cyl(mg["d"] / 2 + 0.05, tip - mg["h"], tip))
    magnet = cyl(mg["d"] / 2, tip - mg["h"], tip)
    parts += [("output_stub", stub, "alu_out"), ("magnet_6x2.5", magnet, "magnet_out")]

    # ---- 軸受 (表示と質量) ----
    brg = cyl(b["od"] / 2, b["z0"], b["z0"] + b["w"]).cut(cyl(b["id"] / 2, b["z0"], b["z0"] + b["w"]))
    parts.append(("bearing_" + b["name"], brg, "steel_out"))

    # ---- v0.9: M3 熱圧入インサート (真ちゅう, 外径 4.5 x 長さ 5.7, 穴は φ4.6 x 6)。面とツライチに置く ----
    def ins_ring(r, z_face, sgn, phase):
        za, zb = sorted([z_face, z_face + sgn * INS3["L"]])
        return ring_bolts(r, INS3["od"], za, zb, 4, phase).cut(ring_bolts(r, INS3["id"], za - 1, zb + 1, 4, phase))
    parts.append(("ins_M3_joint", ins_ring(p["joint_bolt_r"], p["ring_z0"], +1, 45.0), "insert3x4"))     # ⑤ 後ろカップ → リングキャップ
    parts.append(("ins_M3_flange", ins_ring(p["flange_pcd"] / 2, capz1, -1, 0.0), "insert3x4"))         # ① 箱の外からの M3x8
    if p.get("no_out_flange", False):
        parts.append(("ins_M3_hub", ins_ring(p["crank_pcd"] / 2, of_z1, -1, 45.0), "insert3x4_out"))   # ⑥ クランク

    info = dict(z_motor_top=z_top, z_flange_face=capz1, z_out_flange_top=of_z1, z_stub_tip=tip,
                center_distance=a, z_gear=(g0, g1), z_bearing=(b["z0"], b["z0"] + b["w"]))
    return parts, info


derive(P)
P["_stub_len"] = 21.3   # 出力フランジ上面からスタブ先端まで (層構成から決まる。layout.py で上書き)
