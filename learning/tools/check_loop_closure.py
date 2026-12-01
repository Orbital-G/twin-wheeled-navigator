"""Genesis で 4節リンクのループ (MJCF connect) が閉じるかを MuJoCo と比較して確認する。

シナリオ: 空中で自由落下させながら hip に正弦トルクを入れる (接触なし → 機構の動力学だけを比較)。
  - connect の拘束誤差 (coupler 側アンカーと rocker 側アンカーの距離)
  - 受動関節 (knee_passive, spring) の軌道を MuJoCo と比較
使い方: python learning/tools/check_loop_closure.py [--model spring|nospring] [--dt 0.0005 0.002 0.005]
"""
import argparse, pathlib, numpy as np, mujoco

ROOT = pathlib.Path(__file__).resolve().parents[2]
T_END, Z0 = 0.4, 1.0
AMP = 0.3  # --amp で変更 (0.3 だと hip が可動域の端に当たる)


def hip_torque(t):
    return AMP * np.sin(2 * np.pi * 3.0 * t)


def quat_rot(q):  # wxyz -> R
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def mujoco_ref(xml, dt):
    m = mujoco.MjModel.from_xml_path(str(xml)); m.opt.timestep = dt
    d = mujoco.MjData(m); d.qpos[2] = Z0; mujoco.mj_forward(m, d)
    eqs = []
    for i in range(m.neq):
        b1, b2 = m.eq_obj1id[i], m.eq_obj2id[i]
        a1 = m.eq_data[i, :3].copy()
        pw = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ a1
        a2 = d.xmat[b2].reshape(3, 3).T @ (pw - d.xpos[b2])  # q=0 で一致する rocker 側の点
        eqs.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1), a1,
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2), a2))
    names = ["knee_passive_R", "spring_R", "knee_passive_L", "spring_L"]
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
    hip = [m.actuator(n).id for n in ("hip_R", "hip_L")]
    ts, traj, viol = [], [], []
    while d.time < T_END - 1e-9:
        d.ctrl[hip] = hip_torque(d.time); mujoco.mj_step(m, d)
        ts.append(d.time); traj.append(d.qpos[adr].copy())
        viol.append(max(np.linalg.norm((d.xpos[m.body(b1).id] + d.xmat[m.body(b1).id].reshape(3,3) @ p1)
                                       - (d.xpos[m.body(b2).id] + d.xmat[m.body(b2).id].reshape(3,3) @ p2))
                        for b1, p1, b2, p2 in eqs))
    return eqs, names, np.array(ts), np.array(traj), np.array(viol)


def genesis_run(xml, dt, eqs, names, backend, fix):
    import genesis as gs
    kw = dict(default_armature=None) if fix else {}
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=dt, substeps=1), show_viewer=False)
    # 注意: MJCF(pos=...) は worldbody の床ごと動かすので使わない。ベースは qpos で持ち上げる
    r = scene.add_entity(gs.morphs.MJCF(file=str(xml), **kw))
    scene.build()
    q0 = r.get_qpos().clone(); q0[2] = Z0; r.set_qpos(q0)
    hip = [r.get_joint(n).dofs_idx_local[0] for n in ("hip_R", "hip_L")]
    pas = [r.get_joint(n).qs_idx_local[0] for n in names]
    # Genesis のばねは q=0 が中立 (springref を無視) → 一定トルク k*springref を足して補正
    m = mujoco.MjModel.from_xml_path(str(xml))
    sp_dofs, sp_tau = [], []
    for j in range(m.njnt):
        k = m.jnt_stiffness[j]
        if k > 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            sp_dofs.append(r.get_joint(m.joint(j).name).dofs_idx_local[0])
            sp_tau.append(k * m.qpos_spring[m.jnt_qposadr[j]])
    ts, traj, viol, t = [], [], [], 0.0
    while t < T_END - 1e-9:
        r.control_dofs_force(np.full(2, hip_torque(t)), hip)
        if fix and sp_dofs:
            r.control_dofs_force(np.array(sp_tau), sp_dofs)
        scene.step(); t += dt
        q = r.get_qpos().cpu().numpy()
        v = 0.0
        for b1, p1, b2, p2 in eqs:
            l1, l2 = r.get_link(b1), r.get_link(b2)
            w1 = l1.get_pos().cpu().numpy() + quat_rot(l1.get_quat().cpu().numpy()) @ p1
            w2 = l2.get_pos().cpu().numpy() + quat_rot(l2.get_quat().cpu().numpy()) @ p2
            v = max(v, np.linalg.norm(w1 - w2))
        ts.append(t); traj.append(q[pas]); viol.append(v)
    scene.destroy() if hasattr(scene, "destroy") else None
    return np.array(ts), np.array(traj), np.array(viol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="spring", choices=["spring", "nospring"])
    ap.add_argument("--dt", type=float, nargs="+", default=[0.0005, 0.002, 0.005])
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--no-fix", action="store_true", help="armature/springref の補正をしない (Genesis 既定のまま)")
    ap.add_argument("--amp", type=float, default=0.3, help="hip トルク振幅 [N·m]")
    a = ap.parse_args()
    globals()["AMP"] = a.amp
    import genesis as gs
    gs.init(backend=getattr(gs, a.backend), logging_level="error")
    xml = ROOT / f"hardware/v0.5.1/{a.model}/robot.xml"
    eqs, names, tm, qm, vm = mujoco_ref(xml, 0.0005)
    print(f"[mujoco dt=0.0005] max violation {vm.max()*1e3:.3f} mm, passive range "
          + ", ".join(f"{n}={np.ptp(qm[:, i]):.3f}rad" for i, n in enumerate(names)))
    for dt in a.dt:
        tg, qg, vg = genesis_run(xml, dt, eqs, names, a.backend, not a.no_fix)
        qm_i = np.stack([np.interp(tg, tm, qm[:, i]) for i in range(len(names))], 1)
        err = np.abs(qg - qm_i).max(0)
        print(f"[genesis dt={dt}] max violation {vg.max()*1e3:.3f} mm (final {vg[-1]*1e3:.3f}), "
              "max |q - q_mujoco| " + ", ".join(f"{n}={e:.3f}" for n, e in zip(names, err)))


if __name__ == "__main__":
    main()
