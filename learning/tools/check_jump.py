"""TWIN が脚の力だけで跳べるかを MuJoCo で調べる (学習とは独立)。

胴体の傾きを押さえ (縦の動きだけ見る), 脚を縮め切って 0.3 s 待ち, hip を伸ばし切る目標に PD で動かす。
hip のトルク上限はモデルの値 (5010 + 5:1 で 1.2 N·m)。PD のゲインを変えると車輪がどれだけ浮くかを比べる。

結果 (v0.15, 膝のばねは TESS-77244 + 紐): kp 8 / kd 0.3 (balance) は 13 mm しか浮かない。kd が速く伸ばす時の
ブレーキになる。kp 20 / kd 0.1 (drive) で約 77 mm, 0.34 s。トルクを上限で出し続けると 87 mm。

使い方: python learning/tools/check_jump.py [--record]
"""
import argparse
import pathlib
import sys

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "learning"))
sys.path.insert(0, str(ROOT / "learning/tools"))
from twr.cfg import default_cfgs  # noqa: E402
from twr.robot import MjKneeSpring  # noqa: E402

RES, FPS = (480, 360), 30
CROUCH_S, TOTAL_S = 0.3, 0.9


def trial(kp, kd, bang=False, record=False):
    m = mujoco.MjModel.from_xml_path(str(ROOT / default_cfgs()["env"]["model"]))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    knee = MjKneeSpring(m)
    hips = [m.joint(f"hip_{s}") for s in "RL"]
    lo, hi = m.jnt_range[hips[0].id]
    lim = float(m.actuator_forcerange[m.actuator("hip_R").id][1]) if m.actuator_forcelimited[m.actuator("hip_R").id] \
        else 1.2
    wheels = [m.body(f"wheel_{s}").id for s in "RL"]
    r = max(m.geom_size[g][0] for g in range(m.ngeom) if m.geom_bodyid[g] == wheels[0] and m.geom_type[g] == 5)
    base = m.body("base").id
    q0 = d.qpos[3:7].copy()
    rd = cam = None
    frames = []
    if record:
        rd = mujoco.Renderer(m, RES[1], RES[0])
        cam = mujoco.MjvCamera(); cam.distance = 0.9; cam.azimuth = 90.0; cam.elevation = -5.0
    out = {"clear_mm": 0.0, "air_s": 0.0, "z_gain_mm": 0.0}
    z_start = None
    t, next_f = 0.0, 0.0
    while t < TOTAL_S:
        tgt = hi if t < CROUCH_S else lo
        for j in hips:
            e = tgt - d.qpos[j.qposadr[0]]
            tau = 1e3 * e if bang else kp * e - kd * d.qvel[j.dofadr[0]]
            d.qfrc_applied[j.dofadr[0]] = np.clip(tau, -lim, lim)
        d.qpos[3:7] = q0; d.qvel[3:6] = 0.0
        knee.apply(d)
        mujoco.mj_step(m, d); t += m.opt.timestep
        clear = min(d.xpos[w][2] for w in wheels) - r
        if t >= CROUCH_S:
            z_start = d.xpos[base][2] if z_start is None else z_start
            out["clear_mm"] = max(out["clear_mm"], 1e3 * clear)
            out["air_s"] += m.opt.timestep * (clear > 0.004)
            out["z_gain_mm"] = max(out["z_gain_mm"], 1e3 * (d.xpos[base][2] - z_start))
        if rd is not None and t >= next_f:
            cam.lookat[:] = [d.xpos[base][0], d.xpos[base][1], 0.15]
            rd.update_scene(d, cam); frames.append(rd.render().copy()); next_f += 1.0 / FPS / 4  # 1/4 倍速
    out = {k: round(v, 3 if k == "air_s" else 1) for k, v in out.items()}
    return out, frames, lim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="balance と drive のゲインを並べて learning/media/check_jump.mp4 に保存")
    a = ap.parse_args()
    bal, drv = default_cfgs("balance")["env"], default_cfgs("drive")["env"]
    cases = [("balance", bal["hip_kp"], bal["hip_kd"], False), ("drive", drv["hip_kp"], drv["hip_kd"], False),
             ("torque limit", 0, 0, True)]
    vids = {}
    for name, kp, kd, bang in cases:
        res, frames, lim = trial(kp, kd, bang, record=a.record and name != "torque limit")
        gains = "トルクを上限で出し続ける" if bang else f"kp {kp} / kd {kd}"
        print(f"{name:13s} {gains:22s} 車輪の浮き {res['clear_mm']:5.1f} mm, 滞空 {res['air_s']:.2f} s, "
              f"胴体の上昇 {res['z_gain_mm']:.0f} mm (hip 上限 {lim} N·m)")
        if frames:
            vids[name] = (frames, res, kp, kd)
    if a.record:
        from media import save_video
        import cv2
        n = min(len(v[0]) for v in vids.values())
        frames = []
        for i in range(n):
            row = []
            for name, (fr, res, kp, kd) in vids.items():
                img = np.ascontiguousarray(fr[i])
                for k, s in enumerate([f"{name}: kp {kp} kd {kd}", f"clear {res['clear_mm']} mm, air {res['air_s']} s"]):
                    cv2.putText(img, s, (8, img.shape[0] - 40 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 1, cv2.LINE_AA)
                row.append(img)
            frames.append(np.concatenate(row, axis=1))
        b, d = vids["balance"][1], vids["drive"][1]
        save_video("check_jump", frames, FPS, {"engine": "mujoco", "speed": "1/4"},
                   note=f"脚の力だけで跳べるか (胴体の傾きは押さえる, 1/4 倍速)。balance のゲインでは車輪が "
                        f"{b['clear_mm']} mm, drive のゲインでは {d['clear_mm']} mm / {d['air_s']} s 浮く")


if __name__ == "__main__":
    main()
