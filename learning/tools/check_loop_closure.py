"""Genesis で 4節リンクのループ (MJCF connect) が閉じるかを MuJoCo と比較して確認する。

数値テスト: 空中で自由落下させながら hip に正弦トルクを入れる (接触なし → 機構の動力学だけを比較)。
  - connect の拘束誤差 (coupler 側アンカーと rocker 側アンカーの距離)
  - 受動関節 (knee_passive, spring) の軌道を MuJoCo と比較
録画 (--record): 無重力で 3 秒、hip を正弦トルクで振る様子を Genesis | MuJoCo で並べて
  learning/media/loop_closure.mp4 に保存 (最新版のみ残る)。

使い方: python learning/tools/check_loop_closure.py [--dt 0.0005 0.002] [--record]
"""
import argparse, pathlib, sys

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from twr.robot import MjKneeSpring, knee_spring_torque, read_knee_spring  # noqa: E402
ROOT = pathlib.Path(__file__).resolve().parents[2]
PASSIVE = ["knee_passive_R", "spring_R", "knee_passive_L", "spring_L"]
HIPS = ("hip_R", "hip_L")
Z0 = 1.0
MJ_DT = 0.0005

# 録画用のカメラ (ベースを追従、-y 側から見た側面)
CAM_DIST, CAM_ELEV_DEG, RES = 0.55, 15.0, (480, 360)


def quat_rot(q):  # wxyz -> R
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def loop_anchors(m):
    """各 connect について (body1, body1 側アンカー, body2, body2 側アンカー)。body2 側は q=0 で一致する点。"""
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    out = []
    for i in range(m.neq):
        b1, b2 = m.eq_obj1id[i], m.eq_obj2id[i]
        a1 = m.eq_data[i, :3].copy()
        pw = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ a1
        a2 = d.xmat[b2].reshape(3, 3).T @ (pw - d.xpos[b2])
        out.append((m.body(b1).name, a1, m.body(b2).name, a2))
    return out


class Scenario:
    def __init__(self, T, amp, freq, gravity):
        self.T, self.amp, self.freq, self.gravity = T, amp, freq, gravity

    def tau(self, t):
        return self.amp * np.sin(2 * np.pi * self.freq * t)


def run_mujoco(xml, sc, eqs, frame_dt=None):
    m = mujoco.MjModel.from_xml_path(str(xml)); m.opt.timestep = MJ_DT
    if not sc.gravity:
        m.opt.gravity[:] = 0
    d = mujoco.MjData(m); d.qpos[2] = Z0
    knee = MjKneeSpring(m)
    adr = [m.jnt_qposadr[m.joint(n).id] for n in PASSIVE]
    hip = [m.actuator(n).id for n in HIPS]
    rd = cam = None
    if frame_dt:
        rd = mujoco.Renderer(m, RES[1], RES[0])
        cam = mujoco.MjvCamera(); cam.distance = CAM_DIST; cam.azimuth = 90.0; cam.elevation = -CAM_ELEV_DEG
    ts, traj, viol, frames, next_f = [], [], [], [], 0.0
    while d.time < sc.T - 1e-9:
        d.ctrl[hip] = sc.tau(d.time); knee.apply(d); mujoco.mj_step(m, d)
        ts.append(d.time); traj.append(d.qpos[adr].copy())
        viol.append(max(np.linalg.norm((d.xpos[m.body(b1).id] + d.xmat[m.body(b1).id].reshape(3, 3) @ p1)
                                       - (d.xpos[m.body(b2).id] + d.xmat[m.body(b2).id].reshape(3, 3) @ p2))
                        for b1, p1, b2, p2 in eqs))
        if frame_dt and d.time >= next_f - 1e-9:
            cam.lookat[:] = d.xpos[m.body("base").id]
            rd.update_scene(d, cam); frames.append(rd.render().copy()); next_f += frame_dt
    return np.array(ts), np.array(traj), np.array(viol), frames


def run_genesis(xml, sc, eqs, dt, fix, frame_dt=None):
    import genesis as gs
    kw = dict(default_armature=None) if fix else {}
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=dt, substeps=1,
                                                       gravity=(0, 0, -9.81) if sc.gravity else (0, 0, 0)),
                     show_viewer=False)
    # 注意: MJCF(pos=...) は worldbody の床ごと動かすので使わない。ベースは qpos で持ち上げる
    r = scene.add_entity(gs.morphs.MJCF(file=str(xml), **kw))
    cam = scene.add_camera(res=RES, pos=(0, -CAM_DIST, 0), lookat=(0, 0, 0), fov=45, GUI=False) if frame_dt else None
    scene.build()
    q0 = r.get_qpos().clone(); q0[2] = Z0; r.set_qpos(q0)
    hip = [r.get_joint(n).dofs_idx_local[0] for n in HIPS]
    pas = [r.get_joint(n).qs_idx_local[0] for n in PASSIVE]
    # Genesis のばねは q=0 が中立 (springref を無視) → 一定トルク k*springref を足して補正
    m = mujoco.MjModel.from_xml_path(str(xml))
    sp = [(r.get_joint(m.joint(j).name).dofs_idx_local[0], m.jnt_stiffness[j] * m.qpos_spring[m.jnt_qposadr[j]])
          for j in range(m.njnt) if m.jnt_stiffness[j] > 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    kp = read_knee_spring(m)   # 膝のばね (<custom>, 片側だけ): 学習の環境と同じく刻みごとに力を足す
    kd = [r.get_joint(f"knee_passive_{s}").dofs_idx_local[0] for s in "RL"]
    links = [(r.get_link(b1), p1, r.get_link(b2), p2) for b1, p1, b2, p2 in eqs]
    base = r.get_link("base")
    e = np.deg2rad(CAM_ELEV_DEG)
    ts, traj, viol, frames, t, next_f = [], [], [], [], 0.0, 0.0
    while t < sc.T - 1e-9:
        r.control_dofs_force(np.full(2, sc.tau(t)), hip)
        if fix and sp:
            r.control_dofs_force(np.array([s[1] for s in sp]), [s[0] for s in sp])
        if kp is not None:
            r.control_dofs_force(knee_spring_torque(r.get_dofs_position(kd).cpu().numpy(), kp), kd)
        scene.step(); t += dt
        q = r.get_qpos().cpu().numpy()
        v = 0.0
        for l1, p1, l2, p2 in links:
            w1 = l1.get_pos().cpu().numpy() + quat_rot(l1.get_quat().cpu().numpy()) @ p1
            w2 = l2.get_pos().cpu().numpy() + quat_rot(l2.get_quat().cpu().numpy()) @ p2
            v = max(v, np.linalg.norm(w1 - w2))
        ts.append(t); traj.append(q[pas]); viol.append(v)
        if frame_dt and t >= next_f - 1e-9:
            bp = base.get_pos().cpu().numpy()
            cam.set_pose(pos=bp + CAM_DIST * np.array([0, -np.cos(e), np.sin(e)]), lookat=bp)
            frames.append(cam.render()[0].copy()); next_f += frame_dt
    return np.array(ts), np.array(traj), np.array(viol), frames


def compare(tm, qm, tg, qg):
    qm_i = np.stack([np.interp(tg, tm, qm[:, i]) for i in range(len(PASSIVE))], 1)
    return np.abs(qg - qm_i).max(0)


def label(img, text, sub=""):
    img = img.copy()
    cv2.putText(img, text, (8, img.shape[0] - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (8, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def record(xml, model, dt):
    from media import save_video
    fps = 30
    sc = Scenario(T=3.0, amp=0.1, freq=1.0, gravity=False)
    eqs = loop_anchors(mujoco.MjModel.from_xml_path(str(xml)))
    tm, qm, vm, fm = run_mujoco(xml, sc, eqs, frame_dt=1 / fps)
    tg, qg, vg, fg = run_genesis(xml, sc, eqs, dt, True, frame_dt=1 / fps)
    err = compare(tm, qm, tg, qg)
    n = min(len(fm), len(fg))
    frames = []
    for i in range(n):
        t = (i + 1) / fps
        ig, im = np.searchsorted(tg, t), np.searchsorted(tm, t)
        vg_i, vm_i = vg[min(ig, len(vg) - 1)], vm[min(im, len(vm) - 1)]
        frames.append(np.hstack([label(fg[i], "Genesis", f"t={t:.2f}s  loop err {vg_i*1e3:.2f} mm"),
                                 label(fm[i], "MuJoCo (ref)", f"loop err {vm_i*1e3:.2f} mm")]))
    save_video("loop_closure", frames, fps,
               {"model": model, "dt": dt, "g": 0, "hip": f"{sc.amp}sin({sc.freq}Hz)"},
               note=f"無重力で hip を正弦トルク駆動。Genesis 拘束誤差 max {vg.max()*1e3:.2f} mm, "
                    f"受動関節ずれ max {err.max():.3f} rad")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, nargs="+", default=[0.0005, 0.002, 0.005])
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--no-fix", action="store_true", help="armature/springref の補正をしない (Genesis 既定のまま)")
    ap.add_argument("--amp", type=float, default=0.3, help="hip トルク振幅 [N·m] (0.3 だと可動域の端に当たる)")
    ap.add_argument("--record", action="store_true", help="録画して learning/media/loop_closure.mp4 に保存")
    a = ap.parse_args()
    import genesis as gs
    gs.init(backend=getattr(gs, a.backend), logging_level="error")
    from twr.robot import DEFAULT_MODEL
    xml = DEFAULT_MODEL
    eqs = loop_anchors(mujoco.MjModel.from_xml_path(str(xml)))
    sc = Scenario(T=0.4, amp=a.amp, freq=3.0, gravity=True)
    tm, qm, vm, _ = run_mujoco(xml, sc, eqs)
    print(f"[mujoco dt={MJ_DT}] max violation {vm.max()*1e3:.3f} mm, passive range "
          + ", ".join(f"{n}={np.ptp(qm[:, i]):.3f}rad" for i, n in enumerate(PASSIVE)))
    for dt in a.dt:
        tg, qg, vg, _ = run_genesis(xml, sc, eqs, dt, not a.no_fix)
        err = compare(tm, qm, tg, qg)
        print(f"[genesis dt={dt}] max violation {vg.max()*1e3:.3f} mm (final {vg[-1]*1e3:.3f}), "
              "max |q - q_mujoco| " + ", ".join(f"{n}={e:.3f}" for n, e in zip(PASSIVE, err)))
    if a.record:
        record(xml, xml.stem, min(a.dt))


if __name__ == "__main__":
    main()
