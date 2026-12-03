"""
v0.3: model_data.json から URDF と MJCF を生成 (出力座標 R: x 前, y 左, z 上)。
脚リンクの座標は F で作ってあるので, 胴体から脚への関節だけ z 軸まわり 180 度を挟む。
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from linkage import A, B, AC, BD, CD
import layout4 as LY

OUT = sys.argv[1]
D = json.load(open(f"{OUT}/model_data.json"))
P = D["props"]
thA0, thCD0, thB0 = D["thA0"], D["thCD0"], D["thB0"]
lim = D["lim"]
y_leg, y_wh = D["y_leg"] / 1000, D["y_wheel"] / 1000
C0, W0 = LY.C0, LY.W0
bx = D["body"]

HIP = dict(effort=1.2, velocity=90.0, armature=5.3e-4, damping=0.02)       # 5010 x 5:1 (20A ピーク想定)
WHEEL = dict(effort=0.15, velocity=80.0, armature=1.2e-5, damping=0.002)   # GM3506 [仮: 実測で直す]
if LY.VARIANT == "spring":
    # F7556: 3.51 N·mm/deg。屈み切り (クランク -5deg, ロッカ -1.3deg) で最大角 58deg になるよう予圧
    SPRING = dict(k=LY.SPRING["k_nmm_deg"] * 180 / np.pi / 1000, ref_abs=np.radians(-1.28 - LY.SPRING["max_deg"]))
else:
    SPRING = dict(k=0.0, ref_abs=0.0)
GROUND_Z = (W0[1] - LY.WHEEL["r_out"]) / 1000

# 胴体の衝突用の箱 (R 座標)
BOX_C = [-(bx["x0"] + bx["x1"]) / 2000, 0.0, (bx["z0"] + bx["z1"]) / 2000]
BOX_H = [(bx["x1"] - bx["x0"]) / 2000, LY.S / 1000, (bx["z1"] - bx["z0"]) / 2000]


def rel_xz(th, p):
    c, s = np.cos(th), np.sin(th)
    return np.array([c * p[0] + s * p[1], -s * p[0] + c * p[1]])


wc = rel_xz(thCD0, (W0 - C0) / 1000)


def leg(side):
    sg = 1 if side == "R" else -1          # F での y の符号 (R 座標では右脚が -y)
    return dict(
        crank=dict(parent="base", xyzF=[A[0] / 1000, sg * y_leg, A[1] / 1000], d=thA0),
        coupler=dict(parent=f"crank_{side}", xyz=[AC / 1000, 0, 0], d=thCD0 - thA0),
        wheel=dict(parent=f"coupler_{side}", xyz=[wc[0], sg * (y_wh - y_leg), wc[1]], d=-thCD0),
        rocker=dict(parent="base", xyzF=[B[0] / 1000, sg * y_leg, B[1] / 1000], d=thB0),
    )


def F2R(p):
    return [-p[0], -p[1], p[2]]


def fmt(v): return " ".join(f"{x:.6g}" for x in v)
def I6(I): return (I[0][0], I[1][1], I[2][2], I[0][1], I[0][2], I[1][2])


# ======================= URDF =======================
u = ['<?xml version="1.0"?>', '<robot name="twin_wheeled_navigater">',
     f'  <!-- 自動生成 (cad/gen_model4.py, {LY.VARIANT})。x 前, y 左, z 上。q=0 は立ち姿勢 (クランク角 -45deg) -->',
     '  <!-- 脚は4節リンクの閉ループ。URDF では D 点 (coupler と rocker) の拘束を表せないので,',
     '       rocker は胴体から出た別の枝。ループを閉じたシミュレーションは twin_wheeled_navigater.xml (MJCF) を使う -->']


def link_xml(name):
    p = P[name]; ixx, iyy, izz, ixy, ixz, iyz = I6(p["inertia"])
    col = ""
    if name.startswith("wheel"):
        col = f'    <collision><origin xyz="0 0 0" rpy="1.5708 0 0"/><geometry><cylinder radius="{LY.WHEEL["r_out"]/1000}" length="{(LY.WHEEL["z1"]-LY.WHEEL["z0"])/1000:.4f}"/></geometry></collision>\n'
    if name == "base":
        col = f'    <collision><origin xyz="{fmt(BOX_C)}"/><geometry><box size="{fmt([2*h for h in BOX_H])}"/></geometry></collision>\n'
    return (f'  <link name="{name}">\n'
            f'    <inertial><origin xyz="{fmt(p["com"])}"/><mass value="{p["mass"]:.5f}"/>'
            f'<inertia ixx="{ixx:.4e}" iyy="{iyy:.4e}" izz="{izz:.4e}" ixy="{ixy:.4e}" ixz="{ixz:.4e}" iyz="{iyz:.4e}"/></inertial>\n'
            f'    <visual><geometry><mesh filename="meshes/{name}.stl" scale="0.001 0.001 0.001"/></geometry></visual>\n'
            f'{col}  </link>')


u.append(link_xml("base"))
for side in "RL":
    lg = leg(side)
    for part in ["crank", "coupler", "wheel", "rocker"]:
        n = f"{part}_{side}"; j = lg[part]
        u.append(link_xml(n))
        if "xyzF" in j:   # 胴体から: R 座標の位置 + (z 軸 180 度) x (-y 軸まわり d)
            org = f'<origin xyz="{fmt(F2R(j["xyzF"]))}" rpy="0 {-j["d"]:.6f} 3.141593"/>'
        else:
            org = f'<origin xyz="{fmt(j["xyz"])}" rpy="0 {-j["d"]:.6f} 0"/>'
        if part == "crank":
            jt = f'<joint name="hip_{side}" type="revolute"><axis xyz="0 -1 0"/><limit lower="{lim[0]-thA0:.4f}" upper="{lim[1]-thA0:.4f}" effort="{HIP["effort"]}" velocity="{HIP["velocity"]}"/><dynamics damping="{HIP["damping"]}"/>'
        elif part == "wheel":
            jt = f'<joint name="wheel_{side}" type="continuous"><axis xyz="0 -1 0"/><limit effort="{WHEEL["effort"]}" velocity="{WHEEL["velocity"]}"/><dynamics damping="{WHEEL["damping"]}"/>'
        elif part == "coupler":
            jt = f'<joint name="knee_passive_{side}" type="continuous"><axis xyz="0 -1 0"/>'
        else:
            jt = f'<joint name="spring_{side}" type="revolute"><axis xyz="0 -1 0"/><limit lower="-1.2" upper="1.2" effort="10" velocity="100"/>'
        u.append(f'  {jt}<parent link="{j["parent"]}"/><child link="{n}"/>{org}</joint>')
u.append("</robot>")
open(f"{OUT}/twin_wheeled_navigater.urdf", "w").write("\n".join(u))


# ======================= MJCF =======================
def quat(d):        # -y 軸まわりに d
    return [np.cos(d / 2), 0, -np.sin(d / 2), 0]


def quat_from_base(d):  # (z 軸 180 度) x (-y 軸まわり d)
    return [0.0, np.sin(d / 2), 0.0, np.cos(d / 2)]


def inertial(name):
    p = P[name]; ixx, iyy, izz, ixy, ixz, iyz = I6(p["inertia"])
    return f'<inertial pos="{fmt(p["com"])}" mass="{p["mass"]:.5f}" fullinertia="{ixx:.4e} {iyy:.4e} {izz:.4e} {ixy:.4e} {ixz:.4e} {iyz:.4e}"/>'


m = [f'''<mujoco model="twin_wheeled_navigater_{LY.VARIANT}">
  <!-- 自動生成 (cad/gen_model4.py, {LY.VARIANT})。単位 m, kg。x 前, y 左, z 上。q=0 は立ち姿勢 (クランク角 -45deg) -->
  <compiler angle="radian" meshdir="meshes"/>
  <option timestep="0.0005" integrator="implicitfast"/>
  <default>
    <geom contype="0" conaffinity="0" group="1"/>
    <default class="col"><geom contype="1" conaffinity="1" group="3" friction="1.0 0.01 0.001" condim="3"/></default>
  </default>
  <asset>''']
for n in P:
    m.append(f'    <mesh name="{n}" file="{n}.stl" scale="0.001 0.001 0.001"/>')
m.append(f'''    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".7 .7 .7" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="3 3 0.05" material="grid" contype="1" conaffinity="1"/>
    <body name="base" pos="0 0 {-GROUND_Z + 0.002:.4f}">
      <freejoint name="root"/>
      {inertial("base")}
      <geom type="mesh" mesh="base" rgba=".6 .64 .68 1"/>
      <geom class="col" type="box" pos="{fmt(BOX_C)}" size="{fmt(BOX_H)}"/>
      <site name="imu" pos="0 0 0"/>''')
tz = LY.WHEEL
for side in "RL":
    lg = leg(side)
    c, cp, w, r = lg["crank"], lg["coupler"], lg["wheel"], lg["rocker"]
    sref = SPRING["ref_abs"] - thB0
    m.append(f'''      <body name="crank_{side}" pos="{fmt(F2R(c["xyzF"]))}" quat="{fmt(quat_from_base(c["d"]))}">
        {inertial(f"crank_{side}")}
        <joint name="hip_{side}" axis="0 -1 0" range="{lim[0]-thA0:.4f} {lim[1]-thA0:.4f}" armature="{HIP["armature"]}" damping="{HIP["damping"]}"/>
        <geom type="mesh" mesh="crank_{side}" rgba=".83 .34 .16 1"/>
        <body name="coupler_{side}" pos="{fmt(cp["xyz"])}" quat="{fmt(quat(cp["d"]))}">
          {inertial(f"coupler_{side}")}
          <joint name="knee_passive_{side}" axis="0 -1 0" damping="0.001"/>
          <geom type="mesh" mesh="coupler_{side}" rgba=".27 .39 .41 1"/>
          <body name="wheel_{side}" pos="{fmt(w["xyz"])}" quat="{fmt(quat(w["d"]))}">
            {inertial(f"wheel_{side}")}
            <joint name="wheel_{side}" axis="0 -1 0" armature="{WHEEL["armature"]}" damping="{WHEEL["damping"]}"/>
            <geom type="mesh" mesh="wheel_{side}" rgba=".2 .2 .2 1"/>
            <geom class="col" type="cylinder" size="{tz["r_out"]/1000} {(tz["z1"]-tz["z0"])/2000:.4f}" quat="0.70711 -0.70711 0 0"/>
          </body>
        </body>
      </body>
      <body name="rocker_{side}" pos="{fmt(F2R(r["xyzF"]))}" quat="{fmt(quat_from_base(r["d"]))}">
        {inertial(f"rocker_{side}")}
        <joint name="spring_{side}" axis="0 -1 0" stiffness="{SPRING["k"]}" springref="{sref:.4f}" damping="0.002"/>
        <geom type="mesh" mesh="rocker_{side}" rgba=".88 .63 .13 1"/>
      </body>''')
m.append('''    </body>
  </worldbody>
  <contact>
    <exclude body1="base" body2="wheel_L"/><exclude body1="base" body2="wheel_R"/>
  </contact>
  <equality>''')
for side in "RL":
    m.append(f'    <connect name="loop_D_{side}" body1="coupler_{side}" body2="rocker_{side}" anchor="{CD/1000:.5f} 0 0" solref="0.002 1"/>')
m.append(f'''  </equality>
  <actuator>
    <motor name="hip_R" joint="hip_R" ctrlrange="-{HIP["effort"]} {HIP["effort"]}" ctrllimited="true"/>
    <motor name="hip_L" joint="hip_L" ctrlrange="-{HIP["effort"]} {HIP["effort"]}" ctrllimited="true"/>
    <motor name="wheel_R" joint="wheel_R" ctrlrange="-{WHEEL["effort"]} {WHEEL["effort"]}" ctrllimited="true"/>
    <motor name="wheel_L" joint="wheel_L" ctrlrange="-{WHEEL["effort"]} {WHEEL["effort"]}" ctrllimited="true"/>
  </actuator>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
  </sensor>
</mujoco>''')
open(f"{OUT}/twin_wheeled_navigater.xml", "w").write("\n".join(m))
print("ground z", GROUND_Z, "spring", SPRING)
