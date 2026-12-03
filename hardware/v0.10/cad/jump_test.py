"""股関節のトルク上限ごとのジャンプ高さ (MuJoCo, 胴体は鉛直方向だけ動ける)
屈んだ姿勢から股関節に上限いっぱいのトルクをかけて脚を伸ばし, 離陸後は伸ばした姿勢を保つ。
悲観: 股関節のトルクが無負荷速度 W0 で0になるよう直線で落ちる / 楽観: W0 までピークのまま
使い方: python3 -I jump_test.py ../out6_nospring 0.34 0.62 1.2
"""
import sys, re, numpy as np, mujoco
OUT = sys.argv[1]
TAUS = [float(a) for a in sys.argv[2:]] or [0.34, 0.62, 1.2]
import os
KV = float(os.environ.get("KV", 360))
W0 = KV * 14.8 * 2 * np.pi / 60 / 5             # 5010, 4S 公称14.8 V, 減速5 -> 股関節の無負荷速度 [rad/s]
Q_CROUCH, Q_END = 0.65, -0.43                   # q は + が屈む向き (範囲 -0.471 から 0.698)
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"')
xml = xml.replace('<freejoint name="root"/>', '<joint name="root_z" type="slide" axis="0 0 1"/>')
xml = re.sub(r'(<motor name="hip_[RL]" joint="hip_[RL]") ctrlrange="[^"]*"', r'\1 ctrlrange="-5 5"', xml)
m = mujoco.MjModel.from_xml_string(xml)
jh = [m.joint(f"hip_{s}") for s in "RL"]; jz = m.joint("root_z")
wid = [m.body(f"wheel_{s}").id for s in "RL"]
R_W = 0.040

def settle(d, q, tlim=1.2, T=2.0):
    for _ in range(int(T / m.opt.timestep)):
        for k, j in enumerate(jh):
            d.ctrl[k] = np.clip(30 * (q - d.qpos[j.qposadr[0]]) - 0.8 * d.qvel[j.dofadr[0]], -tlim, tlim)
        d.ctrl[2:4] = 0
        mujoco.mj_step(m, d)

def run(tau, mode):
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    settle(d, Q_CROUCH)
    z0 = d.qpos[jz.qposadr[0]]
    zmax, clr, takeoff = z0, 0.0, None
    phase = "push"
    for i in range(int(1.2 / m.opt.timestep)):
        for k, j in enumerate(jh):
            q, w = d.qpos[j.qposadr[0]], d.qvel[j.dofadr[0]]
            if phase == "push":
                lim = tau * max(0.0, 1 - abs(w) / W0) if mode == "悲観" else (tau if abs(w) < W0 else 0.0)
                d.ctrl[k] = -lim
            else:
                d.ctrl[k] = np.clip(30 * (Q_END - q) - 0.8 * w, -tau, tau)
        if phase == "push" and min(d.qpos[j.qposadr[0]] for j in jh) <= Q_END: phase = "hold"
        mujoco.mj_step(m, d)
        z = d.qpos[jz.qposadr[0]]; zmax = max(zmax, z)
        wz = min(d.xpos[b][2] for b in wid) - R_W
        clr = max(clr, wz)
    return zmax, clr

# 立ち姿勢 (q=0) の胴体の高さ
d = mujoco.MjData(m); mujoco.mj_forward(m, d); settle(d, 0.0, T=2.5)
z_stand = d.qpos[jz.qposadr[0]]
print(f"{OUT}  総質量 {sum(m.body_mass):.3f} kg  股関節の無負荷速度 {W0:.0f} rad/s")
for tau in TAUS:
    r = {}
    for mode in ("悲観", "楽観"):
        zmax, clr = run(tau, mode)
        r[mode] = (zmax - z_stand, clr)
    print(f"股関節 {tau:.2f} N·m: 胴体が立ち姿勢から上がる高さ {r['悲観'][0]*100:.1f}〜{r['楽観'][0]*100:.1f} cm, "
          f"車輪と床のすきま {r['悲観'][1]*100:.1f}〜{r['楽観'][1]*100:.1f} cm")
