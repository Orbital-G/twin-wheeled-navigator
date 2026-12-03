import sys, re, numpy as np, mujoco
from linkage import solve
import layout as LY
OUT = sys.argv[1]
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read()
m = mujoco.MjModel.from_xml_path(f"{OUT}/twin_wheeled_navigater.xml"); d = mujoco.MjData(m)
print("total mass [kg]", round(sum(m.body_mass), 4), " nq", m.nq, "nv", m.nv, "nu", m.nu)
mujoco.mj_forward(m, d)
print("loop residual at qpos0 [m]", np.abs(d.efc_pos[d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]).max())
# --- 胴体固定でクランクを掃引し, 車輪中心を幾何解と比較 ---
xf = re.sub(r'<body name="base" pos="0 0 ([0-9.]+)"', lambda g: f'<body name="base" pos="0 0 {float(g.group(1))+0.15}"', xml.replace('<freejoint name="root"/>', ''))
mf = mujoco.MjModel.from_xml_string(xf.replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"'))
df = mujoco.MjData(mf)
jh = mf.joint("hip_L").qposadr[0]; base_z = mf.body("base").pos[2]
errs = []
for deg in [-70, -60, -45, -30, -15, 0, 10]:
    q = np.radians(deg) - LY.TH_A_REF
    for _ in range(4000):
        df.ctrl[0] = np.clip(40 * (q - df.qpos[jh]) - 1.0 * df.qvel[mf.joint("hip_L").dofadr[0]], -1.2, 1.2)
        mujoco.mj_step(mf, df)
    w = df.xpos[mf.body("wheel_L").id] * 1000; w[2] -= base_z * 1000
    th_act = df.qpos[jh] + LY.TH_A_REF
    ref = solve(th_act)["W"]
    res = np.abs(df.efc_pos[df.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]).max() * 1000
    errs.append(np.hypot(w[0] - ref[0], w[2] - ref[1]))
    print(f"thA={np.degrees(th_act):6.1f}  W sim=({w[0]:6.1f},{w[2]:7.1f})  幾何=({ref[0]:6.1f},{ref[1]:7.1f})  ループ誤差 {res:.3f} mm  spring_L={df.qpos[mf.joint('spring_L').qposadr[0]]:+.3f}")
print("max W error [mm]", max(errs))
# --- 簡易バランス: 車輪トルクをピッチ PD + 位置で決める (モデル確認用, 制御設計ではない) ---
def pitch(q):
    w, x, y, z = q; return np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
for name, hipq in [("立ち姿勢 (q=0)", 0.0), ("屈み (q=+0.6)", 0.6)]:
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
    ids = [m.joint(n).qposadr[0] for n in ["hip_L", "hip_R"]]; dv = [m.joint(n).dofadr[0] for n in ["hip_L", "hip_R"]]
    T = 4.0; maxp = 0
    for i in range(int(T / m.opt.timestep)):
        tgt = min(1.0, d.time / 1.0) * hipq
        for k in range(2):
            d.ctrl[k] = np.clip(30 * (tgt - d.qpos[ids[k]]) - 0.8 * d.qvel[dv[k]], -1.2, 1.2)
        th = pitch(d.qpos[3:7]); thd = d.qvel[4]; x = d.qpos[0]; xd = d.qvel[0]
        u = 2.0 * th + 0.12 * thd + 0.6 * x + 0.5 * xd
        d.ctrl[2] = d.ctrl[3] = np.clip(u, -0.3, 0.3)
        mujoco.mj_step(m, d); maxp = max(maxp, abs(th))
    print(f"{name}: {T}s 後 base z={d.qpos[2]:.3f} m, ピッチ={np.degrees(pitch(d.qpos[3:7])):+.1f}deg, 最大ピッチ {np.degrees(maxp):.1f}deg, x={d.qpos[0]*1000:.0f}mm")
# --- 自由落下: 股関節を基準姿勢に PD 保持, 車輪トルク 0 ---
d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
ids = [m.joint(n).qposadr[0] for n in ["hip_L", "hip_R"]]; dv = [m.joint(n).dofadr[0] for n in ["hip_L", "hip_R"]]
for i in range(int(0.6 / m.opt.timestep)):
    for k in range(2):
        d.ctrl[k] = np.clip(-30 * d.qpos[ids[k]] - 0.8 * d.qvel[dv[k]], -1.2, 1.2)
    mujoco.mj_step(m, d)
print("0.6s後: base z [m]", round(d.qpos[2], 4), " hip", np.round([d.qpos[i] for i in ids], 3), " ncon", d.ncon)
