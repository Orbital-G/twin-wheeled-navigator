"""車輪トルクの上限ごとに, 横から押されて耐えられる力積を比べる (MuJoCo)
制御は validate4.py と同じ簡易 PD (学習した方策ではない)。車輪モータは 3506 を 12 V で回す想定で,
トルク上限が回転速度とともに無負荷速度 W0 まで直線で下がる。
使い方: python3 -I push_test.py ../out6_nospring 0.06 0.10 0.12 0.15
"""
import sys, re, numpy as np, mujoco
OUT = sys.argv[1]
LIMS = [float(a) for a in sys.argv[2:]] or [0.06, 0.10, 0.12, 0.15]
W0 = 141 * 12 * 2 * np.pi / 60                 # GM3506: 無負荷 2149-2375 rpm @16 V から KV 約141, 12 V で回す -> 約177 rad/s
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"')
xml = re.sub(r'(<motor name="wheel_[RL]" joint="wheel_[RL]") ctrlrange="[^"]*"', r'\1 ctrlrange="-1 1"', xml)
m = mujoco.MjModel.from_xml_string(xml)
jh = [m.joint(f"hip_{s}") for s in "RL"]; jw = [m.joint(f"wheel_{s}") for s in "RL"]
base = m.body("base").id
def pitch(q):
    w, x, y, z = q; return np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))

def run(lim, J, T_push=0.1):
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
    maxp = 0.0; peak_tau = 0.0; fell = False
    for i in range(int(5.0 / m.opt.timestep)):
        for k, j in enumerate(jh):
            d.ctrl[k] = np.clip(30 * (0 - d.qpos[j.qposadr[0]]) - 0.8 * d.qvel[j.dofadr[0]], -1.2, 1.2)
        th = pitch(d.qpos[3:7]); u = 2.0 * th + 0.12 * d.qvel[4] + 0.6 * d.qpos[0] + 0.5 * d.qvel[0]
        for k, j in enumerate(jw):
            w = d.qvel[j.dofadr[0]]
            tmax = lim * max(0.0, 1 - abs(w) / W0)
            d.ctrl[2 + k] = np.clip(u, -tmax, tmax)
            peak_tau = max(peak_tau, abs(d.ctrl[2 + k]))
        d.xfrc_applied[base, 0] = J / T_push if 2.0 <= d.time < 2.0 + T_push else 0.0
        mujoco.mj_step(m, d)
        if d.time > 2.0: maxp = max(maxp, abs(th))
        if abs(th) > np.radians(60) or d.qpos[2] < 0.05: fell = True; break
    return (not fell), maxp, peak_tau

print(f"{OUT}  車輪の無負荷速度 {W0:.0f} rad/s  (前向きに 0.1 秒押す)")
for lim in LIMS:
    ok_J = 0.0
    for J in np.arange(0.05, 4.01, 0.05):
        ok, _, _ = run(lim, J)
        if not ok: break
        ok_J = J
    _, mp0, pt0 = run(lim, 0.0)
    print(f"車輪トルク上限 {lim:.2f} N·m: 耐えた力積 {ok_J:.2f} N·s まで (押さないときの車輪トルクの最大 {pt0:.3f} N·m)")
