"""
v0.3 の生成: 部品 -> リンクごとの STL (リンク座標), 質量特性, 組立 STEP。
計算は F 座標, 出力の胴体 (base) は R 座標 (F を z 軸まわり 180 度回したもの: x 前, y 左)。
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cadquery as cq
import trimesh
import gears as G
import actuator as ACT
import layout4 as LY
import motor3506 as M3
from linkage import A, B, AC, CD

OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "../out3")
for d in ["meshes", "step", "print_stl", "parts_stl"]:
    os.makedirs(f"{OUT}/{d}", exist_ok=True)

DENS = dict(print=0.9e-6, print_thin=1.1e-6, print_rotor=1.1e-6, print_out=1.1e-6, tpu=0.85e-6,
            steel=7.85e-6, steel_out=7.85e-6, alu_out=2.7e-6, magnet_out=7.5e-6, brass=8.49e-6)
MASS = dict(motor_stator=0.055, motor_rotor=0.040, battery=0.140, mks=0.040, rpi=0.011, dcdc=0.008, pcb_as5048=0.002, rodend=0.003)
# v0.6 の電装: MKS 1 枚 40 g を本体と端子に分ける。電源・信号基板と前面パネルは仮の値
MASS.update(mks=0.030, conn_motor=0.004, conn_power=0.002, conn_usb=0.003, conn_enc=0.001, pwr=0.025, rpi=0.010, hdr=0.003,
            fp_board=0.012, fp_led=0.008, fp_sw=0.001, fp_btn=0.004)
# v0.7 統合基板: 基板と SMD 14 g, XT60 3 g, ネジ端子 2 g x2, 電解 1.5 g, コイル 1 g, IMU モジュール 3 g
MASS.update(pwr=0.014, ib_xt60=0.003, ib_term=0.002, ib_cap=0.0015, ib_ind=0.001, ib_imu=0.003)
# v0.8 Pi 4 にした: Pi 4 本体 46 g, 40 ピンのソケット 4 g, ヒートシンク 6 g, リボン線 8 g, L 型 USB プラグ 6 g, USB の線 12 g,
# 統合基板 v0.6 の VH (ハウジング込み) 3 g, 2x20 箱型ヘッダとソケット 5 g。棚は樹脂の密度から
MASS.update(rpi4=0.046, idc=0.004, hs=0.006, ribbon=0.008, usb_plug=0.006, cable=0.012, ib_vh=0.003, ib_idc=0.005)
MASS.update({f"m3506_{k}": v for k, v in M3.MASS.items()})
# v0.9: 熱圧入インサート (真ちゅう) と押さえ, 棚の受けのインサート
MASS.update(insert3=0.0004, insert3x4=0.0016, insert3x4_out=0.0016, insert25=0.00025, insert2=0.00015)
# v0.10: PH 縦型 (ハウジング込み) 0.8 g, 押しボタン PS1024 4 g, 緊急停止 (手持ち, 仮) 頭 12 g と胴 18 g
MASS.update(ib_ph=0.0008, sw_btn=0.004, estop_head=0.012, estop_body=0.018)

gp = G.make_all(ring_od=ACT.P["shell_od"])
act_parts, act_info = ACT.build(gp)
print("actuator", json.dumps(act_info))

def act_to_body(s):
    return s.rotate((0, 0, 0), (1, 0, 0), -90).translate((A[0], LY.YA, A[1]))

parts = []   # (name, shape, material, link)  すべて F 座標
lower = LY.lower_leg_parts()
upper = LY.upper_leg_parts()
for side, sg in [("R", 1), ("L", -1)]:
    mir = (lambda s: s) if sg > 0 else LY.mirror_y
    for nm, s, mat in act_parts:
        link = f"crank_{side}" if mat.endswith("_out") else "base"
        parts.append((f"act_{nm}_{side}", mir(act_to_body(s)), mat, link))
    for nm, s, mat, link in lower + upper:
        parts.append((f"{nm}_{side}", mir(s), mat, "base" if link == "side" else f"{link}_{side}"))
box_shell, lid = LY.body_box()
parts.append(("body_box", box_shell, "print", "base"))
parts.append(("body_lid", lid, "print", "base"))
parts += LY.body_insert_parts()
for nm, s, mat in LY.body_inner_parts():
    parts.append((nm, s, mat, "base"))

# ---------------- リンク座標 (F) ----------------
ref = LY.ref
thA0, thCD0, thB0 = LY.TH_A_REF, ref["thCD"], ref["thB"]
FR = {"base": (np.zeros(3), 0.0)}
for side, sg in [("R", 1), ("L", -1)]:
    FR[f"crank_{side}"] = (np.array([A[0], sg * LY.Y_LEG, A[1]]), thA0)
    FR[f"coupler_{side}"] = (np.array([LY.C0[0], sg * LY.Y_LEG, LY.C0[1]]), thCD0)
    FR[f"rocker_{side}"] = (np.array([B[0], sg * LY.Y_LEG, B[1]]), thB0)
    FR[f"wheel_{side}"] = (np.array([LY.W0[0], sg * LY.Y_WHEEL, LY.W0[1]]), 0.0)

def to_link(s, link):
    if link == "base":   # 胴体は R 座標 (z 軸まわり 180 度)
        return s.rotate((0, 0, 0), (0, 0, 1), 180)
    o, th = FR[link]
    return s.translate(tuple(-o)).rotate((0, 0, 0), (0, 1, 0), np.degrees(th))

# ---------------- STL と質量特性 ----------------
links, vis, report = {}, {}, []
for nm, s, mat, link in parts:
    path = f"{OUT}/parts_stl/{nm}.stl"
    tol = (0.15, 0.6) if nm.startswith("spring_F7556") else (0.05, 0.2)
    cq.exporters.export(to_link(s, link), path, tolerance=tol[0], angularTolerance=tol[1])
    m = trimesh.load(path)
    vol = abs(m.volume)
    mass = MASS[mat] if mat in MASS else DENS[mat] * vol
    mp = m if m.is_watertight else m.convex_hull
    if not m.is_watertight:
        print("note: 凸包で質量特性を計算", nm)
    mp.density = mass / abs(mp.volume)
    links.setdefault(link, []).append((nm, mp, mass)); vis.setdefault(link, []).append(m)
    report.append((link, nm, mat, round(mass * 1000, 1)))

def combine(items):
    M = sum(i[2] for i in items)
    com = sum(i[2] * i[1].center_mass for i in items) / M
    I = np.zeros((3, 3))
    for _, m, mass in items:
        d = m.center_mass - com
        I += m.moment_inertia + mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M, com, I

props = {}
for link, items in links.items():
    M, com, I = combine(items)
    vm = trimesh.util.concatenate(vis[link])
    if len(vm.faces) > 150000:   # MuJoCo の STL は 20 万面まで
        vm = vm.simplify_quadric_decimation(face_count=150000)
    vm.export(f"{OUT}/meshes/{link}.stl")
    props[link] = dict(mass=M, com=(com / 1000).tolist(), inertia=(I / 1e6).tolist())

json.dump(dict(props=props, frames={k: (v[0] / 1000).tolist() + [v[1]] for k, v in FR.items()},
               variant=LY.VARIANT, layers=LY.LAY, y_leg=LY.Y_LEG, y_wheel=LY.Y_WHEEL, act_info=act_info,
               thA0=thA0, thCD0=thCD0, thB0=thB0, lim=list(LY.TH_A_LIM), body=LY.BODY, report=report),
          open(f"{OUT}/model_data.json", "w"), indent=1, default=float)
tot = sum(p["mass"] for p in props.values())
for k, v in sorted(props.items()):
    print(f"{k:12s} {v['mass']*1000:7.1f} g  com {np.round(np.array(v['com'])*1000,1)}")
print(f"TOTAL {tot*1000:.0f} g")

# ---------------- STEP ----------------
asm = cq.Assembly(name=f"twin_wheeled_navigater_v0_4_{LY.VARIANT}")
for nm, s, mat, link in parts:
    asm.add(s.rotate((0, 0, 0), (0, 0, 1), 180), name=nm)   # R 座標
asm.save(f"{OUT}/step/robot_assembly_ref_pose.step")
asm_a = cq.Assembly(name="actuator_5010_5to1")
for nm, s, mat in act_parts:
    asm_a.add(s, name=nm)
    if mat.startswith("print"):
        cq.exporters.export(s, f"{OUT}/print_stl/act_{nm}.stl", tolerance=0.01, angularTolerance=0.1)
        cq.exporters.export(s, f"{OUT}/step/act_{nm}.step")
asm_a.save(f"{OUT}/step/actuator_5010_5to1_assembly.step")
for nm, s, mat, link in parts:
    if nm.endswith("_R") and nm.split("_")[0] in ("crank", "rocker", "outer", "post", "hip", "spacer", "spring") and mat.startswith("print"):
        loc = to_link(s, link) if link != "base" else s.rotate((0, 0, 0), (0, 0, 1), 180)
        cq.exporters.export(loc, f"{OUT}/print_stl/{nm}.stl", tolerance=0.01, angularTolerance=0.1)
        cq.exporters.export(loc, f"{OUT}/step/{nm}.step")
for nm, s, mat, link in parts:
    if nm == "wheel_tpu_R":
        cq.exporters.export(to_link(s, link), f"{OUT}/print_stl/{nm}.stl", tolerance=0.01, angularTolerance=0.1)
        cq.exporters.export(to_link(s, link), f"{OUT}/step/{nm}.step")
for nm, s in [("body_box", box_shell), ("body_lid", lid)]:
    r = s.rotate((0, 0, 0), (0, 0, 1), 180)
    cq.exporters.export(r, f"{OUT}/print_stl/{nm}.stl", tolerance=0.01, angularTolerance=0.1)
    cq.exporters.export(r, f"{OUT}/step/{nm}.step")
print("done")
