import os, sys, numpy as np, mujoco
OUT = sys.argv[1]
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"')
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
def pitch(q):
    w, x, y, z = q; return np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
ids = [m.joint(n).qposadr[0] for n in ["hip_R", "hip_L"]]; dv = [m.joint(n).dofadr[0] for n in ["hip_R", "hip_L"]]
for hipq in (0.0, 0.6):
    mujoco.mj_resetData(m, d); taus = []
    for i in range(int(4.0 / m.opt.timestep)):
        tgt = min(1.0, d.time) * hipq
        for k in range(2):
            d.ctrl[k] = np.clip(30 * (tgt - d.qpos[ids[k]]) - 0.8 * d.qvel[dv[k]], -1.2, 1.2)
        th = pitch(d.qpos[3:7]); u = 2.0 * th + 0.12 * d.qvel[4] + 0.6 * d.qpos[0] + 0.5 * d.qvel[0]
        d.ctrl[2] = d.ctrl[3] = np.clip(u, -0.15, 0.15)
        mujoco.mj_step(m, d)
        if d.time > 3: taus.append(d.ctrl[0])
    print(f"q={hipq}: 股関節の保持トルク 平均 {np.mean(taus):+.3f} Nm (+ が屈む向き)")
