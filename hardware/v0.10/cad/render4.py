"""v0.3 の図: 全体 (基準姿勢), 側面 3 姿勢, 箱の中身 (カットアウェイ)"""
import os, sys, json, numpy as np, mujoco, trimesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import shade, layout4 as LY
OUT = sys.argv[1]
D = json.load(open(f"{OUT}/model_data.json"))
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"').replace('<freejoint name="root"/>', '')
import re as _re
xml = _re.sub(r'<body name="base" pos="0 0 ([0-9.]+)"', lambda g: f'<body name="base" pos="0 0 {float(g.group(1))+0.15}"', xml)   # 床に当たらないよう持ち上げる
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
import palette
COL = dict(act_ins="#c8a040") | palette.ELEC | dict(body_box="#b8c0c8", body_lid="#d0d6dc", act_shell="#8d96a0", act_motor="#4d555e", battery="#e8b860", MKS="#6fb48a", RPi="#5a9ad0",
           DCDC="#c06070", crank="#d4572a", rocker="#e0a020", outer_plate="#9aa3ad", post="#9aa3ad", AS5048="#2e8b57", unit_bottom="#44636a",
           unit_encoder="#5b7d84", unit_C="#333333", unit_phi6="#999999", unit_Insert="#c8a040", m3506_stator="#8c9197", m3506_rotor="#26262b",
           m3506_AS5048A="#1a6b3c", m3506_shaft="#bbbbbb", m3506_magnet="#c03030", wheel_hub="#3a6ea8", tire="#202020", torsion="#666666",
           shaft_B="#aaaaaa", pin_D="#aaaaaa", act_="#5b8fd1", wheel_tpu="#2a2a2e", rod_end="#c8c8c8", rod_M3="#b0b0b0", bolt="#888888", spacer="#e0a020", rocker_hub="#e0a020", spring_F7556="#555555", spring_arm="#e0a020", spring_stop="#777777", hip_encoder_cap="#5b7d84", AS5048A_hip="#1a6b3c")
def color(nm):
    for k, v in COL.items():
        if nm.startswith(k): return v
    return "#999999"
parts = {}
for link, nm, mat, g in D["report"]:
    parts[nm] = (link, trimesh.load(f"{OUT}/parts_stl/{nm}.stl"))
jh = {s: m.joint(f"hip_{s}").qposadr[0] for s in "RL"}
def pose(deg, skip=()):
    q = np.radians(deg) - LY.TH_A_REF
    mujoco.mj_resetData(m, d)
    for _ in range(6000):
        for k, s in enumerate("RL"):
            d.ctrl[k] = np.clip(40 * (q - d.qpos[jh[s]]) - 1.0 * d.qvel[m.joint(f"hip_{s}").dofadr[0]], -1.2, 1.2)
        mujoco.mj_step(m, d)
    z0 = m.body("base").pos[2] * 1000
    items = []
    for nm, (link, mesh) in parts.items():
        if any(nm.startswith(s) for s in skip): continue
        bid = m.body(link).id
        v = mesh.vertices @ d.xmat[bid].reshape(3, 3).T + d.xpos[bid] * 1000 - np.array([0, 0, z0])
        items.append((trimesh.Trimesh(v, mesh.faces, process=False), color(nm)))
    return items
lims = ((-110, 130), (-120, 120), (-180, 60))
items = pose(-45)
fig = plt.figure(figsize=(16, 13))
for i, (ttl, view) in enumerate([("斜め前から", (22, -50)), ("右側面", (0, -90)), ("正面", (0, 0)), ("上面 (蓋を外して)", (89, -90))]):
    ax = fig.add_subplot(2, 2, i + 1, projection="3d")
    it = items if i < 3 else pose(-45, skip=("body_lid",))
    shade.draw(ax, it, lims, view); ax.set_title(ttl, fontsize=14)
plt.tight_layout(); plt.savefig(f"{OUT}/render_ref_pose.png", dpi=80); shade.crop(f"{OUT}/render_ref_pose.png")
# 側面 3 姿勢 (右から)
fig = plt.figure(figsize=(18, 7))
for i, (deg, ttl) in enumerate([(-72, "伸び切り (クランク角 -72deg)"), (-45, "立ち姿勢 q=0 (-45deg)"), (-5, "屈み切り (-5deg)")]):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    shade.draw(ax, pose(deg), ((-120, 120), (-120, 120), (-180, 60)), (0, -90)); ax.set_title(ttl, fontsize=13)
plt.tight_layout(); plt.savefig(f"{OUT}/side_three_poses.png", dpi=75); shade.crop(f"{OUT}/side_three_poses.png")
# 箱のカットアウェイ (右半分と蓋を外す)
cut = []
right_leg = tuple(n for n in parts if n.endswith("_R") and not n.startswith("act_"))
for mesh, c in pose(-45, skip=("body_lid",) + right_leg):
    if c in (COL["body_box"],):
        sl = mesh.slice_plane([0, 0, 0], [0, 1, 0])
        if sl is not None and len(sl.faces): cut.append((sl, c))
    else:
        cut.append((mesh, c))
fig = plt.figure(figsize=(12, 9)); ax = fig.add_subplot(projection="3d")
shade.draw(ax, cut, ((-120, 100), (-110, 110), (-80, 60)), (25, -60)); ax.set_title("箱の中 (右側の壁と蓋を外した状態)", fontsize=14)
plt.savefig(f"{OUT}/body_cutaway.png", dpi=85); shade.crop(f"{OUT}/body_cutaway.png")
print("ok")
