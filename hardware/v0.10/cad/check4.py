"""姿勢ごとに部品メッシュを MuJoCo の運動学で置き, 別リンクの部品同士の干渉 (めり込み深さ) を調べる"""
import os, sys, json, re, numpy as np, mujoco, trimesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout4 as LY
OUT = sys.argv[1]
D = json.load(open(f"{OUT}/model_data.json"))
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"').replace('<freejoint name="root"/>', '')
import re as _re
xml = _re.sub(r'<body name="base" pos="0 0 ([0-9.]+)"', lambda g: f'<body name="base" pos="0 0 {float(g.group(1))+0.15}"', xml)   # 床に当たらないよう持ち上げる
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
meshes = {}
for link, nm, mat, g in D["report"]:
    meshes[nm] = (link, trimesh.load(f"{OUT}/parts_stl/{nm}.stl"))
# 組み付けで接している (はめあい) 組は除外: 同じリンク内は見ない。リンクをまたぐ軸と穴の組だけ手で除外
ALLOW = [("bolt_D", "rod_end_D"), ("bolt_D", "unit_"), ("bolt_B", "rod_end_B"), ("bolt_B", "spacer_B"), ("bolt_B", "outer_plate"),
         ("bolt_B", "body_box"), ("spacer_B", "rod_end_B"), ("spacer_B", "body_box"), ("spacer_B", "outer_plate"), ("rod_M3", "rod_end"),
         ("rod_M3", "rocker_hub"), ("shaft_B5", "rocker_hub"), ("shaft_B5", "outer_plate"), ("shaft_B5", "body_box"), ("shaft_B5", "spring"),
         ("spring_F7556", "spring_"), ("hip_encoder_cap", "outer_plate"), ("AS5048A_hip", "hip_encoder_cap"), ("spring_stop_pin", "body_box"),
         ("wheel_tpu", "m3506_rotor"), ("rod_end_D", "unit_"), ("bolt_D", "rocker_hub"), ("unit_phi6_shaft", "crank_"), ("pin_D", "unit_C-B673ZZ"), ("pin_D", "unit_bottom_leg"), ("act_output_stub", "crank_"),
         ("act_carrier_upper_output", "crank_"), ("shaft_B", "rocker_"), ("act_magnet", "crank_"), ("unit_phi6_shaft", "unit_"),
         ("act_bearing", "act_"), ("act_planet", "act_"), ("act_carrier", "act_"), ("act_sun", "act_"), ("act_output_stub", "outer_plate"),
         ("act_carrier_upper_output", "body_box"), ("shaft_B", "body_box"), ("shaft_B", "outer_plate"), ("shaft_B", "torsion_spring"),
         ("m3506_rotor", "m3506_"), ("m3506_shaft_35", "m3506_"), ("m3506_magnet", "m3506_"), ("m3506_shaft_35", "unit_"),
         ("m3506_rotor", "unit_encoder"), ("wheel_hub", "m3506_rotor"), ("unit_bottom_leg", "pin_D"),
         ("standoff", "MKS"), ("standoff", "PWR"), ("standoff", "RPi"), ("RPi_GPIO", "PWR"), ("RPi_GPIO", "RPi"), ("conn_", "MKS"),
         ("FP_", "FP_"), ("FP_", "body_box"), ("IB_", "PWR"), ("bolt_flange", "body_box"), ("bolt_flange", "act_shell"),
         ("standoff", "Pi_shelf"), ("RPi4", "Pi_shelf"), ("RPi4", "RPi4"), ("ribbon", "RPi4_GPIO"), ("ribbon", "IB_J10"),
         ("USB_plug_A", "RPi4_board"), ("USB_plug_B", "conn_usb"), ("cable_USB", "USB_plug"),
         ("IB_bracket", "body_box"), ("Pi_shelf", "body_box"), ("act_ins", "act_"), ("act_ins", "body_box"), ("act_ins", "crank_"),
         ("act_ins", "bolt_flange"), ("ins_", "body_box"), ("ins_", "body_lid")]
def allowed(a, b):
    for p, q in ALLOW:
        if (a.startswith(p) and b.startswith(q)) or (b.startswith(p) and a.startswith(q)):
            return True
    return False
jh = {s: m.joint(f"hip_{s}").qposadr[0] for s in "RL"}
for deg in [-72, -65, -55, -45, -35, -25, -15, -5]:
    q = np.radians(deg) - LY.TH_A_REF
    mujoco.mj_resetData(m, d)
    for _ in range(6000):
        for k, s in enumerate("RL"):
            d.ctrl[k] = np.clip(40 * (q - d.qpos[jh[s]]) - 1.0 * d.qvel[m.joint(f"hip_{s}").dofadr[0]], -1.2, 1.2)
        mujoco.mj_step(m, d)
    cm = trimesh.collision.CollisionManager()
    for nm, (link, mesh) in meshes.items():
        bid = m.body(link).id
        T = np.eye(4); T[:3, :3] = d.xmat[bid].reshape(3, 3); T[:3, 3] = d.xpos[bid] * 1000
        cm.add_object(nm, mesh, transform=T)
    hit, names, data = cm.in_collision_internal(return_names=True, return_data=True)
    bad = {}
    for c in data:
        a, b = sorted(c.names)
        la, lb = meshes[a][0], meshes[b][0]
        if allowed(a, b): continue
        if la == lb and la != "base": continue
        INNER = ("battery", "MKS", "RPi", "DCDC", "body_box", "act_shell", "act_motor", "spring_F7556", "spring_stop",
                 "conn_", "PWR", "standoff", "FP_", "IB_", "Pi_shelf", "ribbon", "USB_", "cable_")
        if la == lb == "base" and not (a.startswith(INNER) and b.startswith(INNER)):
            continue
        bad[(a, b)] = max(bad.get((a, b), 0), c.depth)
    real = {k: v for k, v in bad.items() if v > 0.3}
    th = np.degrees(d.qpos[jh["R"]] + LY.TH_A_REF)
    print(f"クランク角 {deg:4d} deg (実際 {th:6.1f}): 干渉 {len(real)} 組")
    for (a, b), v in sorted(real.items(), key=lambda x: -x[1])[:25]:
        print(f"    {a} x {b}: {v:.2f} mm")
