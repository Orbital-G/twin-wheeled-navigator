import os, sys, re, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from linkage import solve
import layout3 as LY
OUT = sys.argv[1]
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"')
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print("total mass [kg]", round(sum(m.body_mass), 4))
eq = lambda dd: np.abs(dd.efc_pos[dd.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]).max() if (dd.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY).any() else 0
print("loop residual at qpos0 [m]", eq(d))
com = d.subtree_com[m.body("base").id]; wR = d.xpos[m.body("wheel_R").id]; wL = d.xpos[m.body("wheel_L").id]
print(f"全体重心 x={com[0]*1000:.1f} mm, 車輪中心 x={wR[0]*1000:.1f} mm (重心は車輪より {(com[0]-wR[0])*1000:+.1f} mm), 重心高さ {com[2]*1000:.0f} mm, 車輪 y=({wR[1]*1000:.0f}, {wL[1]*1000:.0f})")
# 胴体固定でクランク掃引
xf = re.sub(r'<body name="base" pos="0 0 ([0-9.]+)"', lambda g: f'<body name="base" pos="0 0 {float(g.group(1))+0.15}"', xml.replace('<freejoint name="root"/>', ''))
mf = mujoco.MjModel.from_xml_string(xf); df = mujoco.MjData(mf)
jh = mf.joint("hip_R").qposadr[0]; dv = mf.joint("hip_R").dofadr[0]; base_z = mf.body("base").pos[2]
errs = []
for deg in [-72, -60, -45, -30, -15, -5]:
    q = np.radians(deg) - LY.TH_A_REF
    for _ in range(4000):
        df.ctrl[0] = np.clip(40 * (q - df.qpos[jh]) - 1.0 * df.qvel[dv], -1.2, 1.2)
        mujoco.mj_step(mf, df)
    w = df.xpos[mf.body("wheel_R").id] * 1000; w[2] -= base_z * 1000
    th = df.qpos[jh] + LY.TH_A_REF; ref = solve(th)["W"]
    errs.append(np.hypot(-w[0] - ref[0], w[2] - ref[1]))
    print(f"thA={np.degrees(th):6.1f}  W(R座標) x={w[0]:6.1f} z={w[2]:7.1f}  幾何(F) x={ref[0]:6.1f} z={ref[1]:7.1f}  ループ誤差 {eq(df)*1000:.3f} mm")
print("max W error [mm]", round(max(errs), 2))
def pitch(q):
    w, x, y, z = q; return np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
SGN = float(os.environ.get("SGN", "1"))
for name, hipq in [("立ち姿勢 q=0", 0.0), ("屈み q=+0.6", 0.6)]:
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
    ids = [m.joint(n).qposadr[0] for n in ["hip_R", "hip_L"]]; dvs = [m.joint(n).dofadr[0] for n in ["hip_R", "hip_L"]]
    maxp = 0
    for i in range(int(4.0 / m.opt.timestep)):
        tgt = min(1.0, d.time) * hipq
        for k in range(2):
            d.ctrl[k] = np.clip(30 * (tgt - d.qpos[ids[k]]) - 0.8 * d.qvel[dvs[k]], -1.2, 1.2)
        th = pitch(d.qpos[3:7]); u = 2.0 * th + 0.12 * d.qvel[4] + 0.6 * d.qpos[0] + 0.5 * d.qvel[0]
        d.ctrl[2] = d.ctrl[3] = np.clip(SGN * u, -0.15, 0.15)
        mujoco.mj_step(m, d); maxp = max(maxp, abs(th))
    print(f"{name}: 4s 後 base z={d.qpos[2]:.3f} m, ピッチ {np.degrees(pitch(d.qpos[3:7])):+.1f}deg, 最大 {np.degrees(maxp):.1f}deg, x={d.qpos[0]*1000:.0f} mm")
