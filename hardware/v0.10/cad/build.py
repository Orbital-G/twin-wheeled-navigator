"""
全体を生成: 部品 -> リンクごとの STL (リンク座標), 質量特性, 組立 STEP
出力: ../out/
"""
import os, json, sys
import numpy as np
import cadquery as cq
import trimesh
import gears as G
import actuator as ACT
import layout as LY
from linkage import A, B, AC, BD, CD, CW, DW

OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "../out")
for d in ["meshes", "step", "print_stl", "parts_stl"]:
    os.makedirs(f"{OUT}/{d}", exist_ok=True)

# 密度 [kg/mm^3] (3Dプリントは充填率込みの実効値), または固定質量 [kg]
DENS = dict(print=0.9e-6, print_thin=1.1e-6, print_rotor=1.1e-6, print_out=1.1e-6, tpu=0.85e-6,
            steel=7.85e-6, steel_out=7.85e-6, alu_out=2.7e-6, magnet=7.5e-6, magnet_out=7.5e-6)
MASS = dict(motor_stator=0.055, motor_rotor=0.040, wheel_stator=0.045, wheel_rotor=0.040,
            battery=0.185, mks=0.040, rpi=0.011, dcdc=0.008, pcb_as5048=0.003)

# ---------------- 部品生成 ----------------
gp = G.make_all(ring_od=ACT.P["shell_od"])
worst, ms, mr = G.check_mesh(gp, n=40)
print(f"gear check: 干渉 {worst:.4f} mm2, すきま sun-planet {ms:.3f}, planet-ring {mr:.3f}")

# 層構成 -> スタブ長
ACT.derive()
info0 = dict(z_out_flange_top=ACT.P["cap_z1"] + 4.5 + ACT.P["out_flange_t"], z_flange_face=ACT.P["cap_z1"])
Ly = LY.layers(info0)
ACT.P["_stub_len"] = (Ly["outer"][1] - 0.5) - Ly["crank"][0]
act_parts, act_info = ACT.build(gp)
Ly = LY.layers(act_info)
print("layers", json.dumps(Ly))
print("actuator", json.dumps(act_info))

def act_to_body(s):
    return s.rotate((0, 0, 0), (1, 0, 0), -90).translate((A[0], LY.YA, A[1]))

parts = []   # (name, cq.Workplane, material, link)   左右・胴体すべて胴体座標
for side, sgn in [("L", 1), ("R", -1)]:
    for nm, s, mat in act_parts:
        link = f"crank_{side}" if mat.endswith("_out") else "base"
        sb = act_to_body(s)
        parts.append((f"act_{nm}_{side}", sb if sgn > 0 else LY.mirror_y(sb), mat, link))
    lp, yc = LY.leg_parts(Ly)
    for nm, s, mat, link in lp:
        parts.append((f"{nm}_{side}", s if sgn > 0 else LY.mirror_y(s), mat, f"{link}_{side}"))
    for nm, s, mat, link in LY.body_parts(Ly):
        parts.append((f"{nm}_{side}", s if sgn > 0 else LY.mirror_y(s), mat, "base"))
for nm, s, mat in LY.body_center_parts(Ly):
    parts.append((nm, s, mat, "base"))

# ---------------- リンク座標 ----------------
ref = LY.ref
thA0 = LY.TH_A_REF
thCD0 = ref["thCD"]; thB0 = ref["thB"]
y_side_out = Ly["side"][1]
FR = {"base": (np.zeros(3), 0.0)}
for side, sgn in [("L", 1), ("R", -1)]:
    FR[f"crank_{side}"] = (np.array([A[0], sgn * y_side_out, A[1]]), thA0)
    FR[f"coupler_{side}"] = (np.array([LY.C0[0], sgn * y_side_out, LY.C0[1]]), thCD0)
    FR[f"rocker_{side}"] = (np.array([B[0], sgn * y_side_out, B[1]]), thB0)
    FR[f"wheel_{side}"] = (np.array([LY.W0[0], sgn * yc, LY.W0[1]]), 0.0)

def to_link(s, link):
    o, th = FR[link]
    return s.translate(tuple(-o)).rotate((0, 0, 0), (0, 1, 0), np.degrees(th))

# ---------------- STL と質量特性 ----------------
def mesh_of(s, path):
    cq.exporters.export(s, path, tolerance=0.05, angularTolerance=0.2)
    return trimesh.load(path)

links = {}
vis = {}
report = []
for nm, s, mat, link in parts:
    sl = to_link(s, link)
    path = f"{OUT}/parts_stl/{nm}.stl"
    m = mesh_of(sl, path)
    vol = abs(m.volume)
    mass = MASS[mat] if mat in MASS else DENS[mat] * vol
    mp = m
    if not m.is_watertight:
        mp = m.convex_hull          # 質量特性だけ凸包で代用 (質量は固定値なので重心と慣性の近似)
        print("note: 凸包で質量特性を計算", nm)
    mp.density = mass / abs(mp.volume)
    links.setdefault(link, []).append((nm, mp, mass))
    vis.setdefault(link, []).append(m)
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
    mesh = trimesh.util.concatenate(vis[link])
    mesh.export(f"{OUT}/meshes/{link}.stl")
    props[link] = dict(mass=M, com=(com / 1000).tolist(), inertia=(I / 1e6).tolist())   # kg, m, kg m^2

json.dump(dict(props=props, frames={k: (v[0] / 1000).tolist() + [v[1]] for k, v in FR.items()},
               layers=Ly, act_info=act_info, thA0=thA0, thCD0=thCD0, thB0=thB0, yc=yc,
               lim=list(LY.TH_A_LIM), report=report), open(f"{OUT}/model_data.json", "w"), indent=1, default=float)

tot = sum(p["mass"] for p in props.values())
for k, v in sorted(props.items()):
    print(f"{k:12s} {v['mass']*1000:7.1f} g  com {np.round(np.array(v['com'])*1000,1)}")
print(f"TOTAL {tot*1000:.0f} g")

# ---------------- 印刷用部品 (アクチュエータ座標) と STEP ----------------
asm_act = cq.Assembly(name="actuator_5010_5to1")
for nm, s, mat in act_parts:
    asm_act.add(s, name=nm)
    if mat.startswith("print"):
        cq.exporters.export(s, f"{OUT}/print_stl/{nm}.stl", tolerance=0.01, angularTolerance=0.1)
        cq.exporters.export(s, f"{OUT}/step/{nm}.step")
asm_act.save(f"{OUT}/step/actuator_5010_5to1_assembly.step")

asm = cq.Assembly(name="twin_wheeled_navigater")
for nm, s, mat, link in parts:
    asm.add(s, name=nm)
asm.save(f"{OUT}/step/robot_assembly_ref_pose.step")
for nm, s, mat, link in parts:
    if link != "base" and nm.endswith("_L") and mat.startswith("print"):
        cq.exporters.export(to_link(s, link), f"{OUT}/print_stl/{nm}.stl", tolerance=0.01, angularTolerance=0.1)
        cq.exporters.export(to_link(s, link), f"{OUT}/step/{nm}.step")
for nm, s, mat, link in parts:
    if link == "base" and nm.endswith("_L") and mat.startswith("print") and not nm.startswith("act_"):
        cq.exporters.export(s, f"{OUT}/print_stl/{nm}.stl", tolerance=0.01, angularTolerance=0.1)
print("done")
