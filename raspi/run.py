"""TWIN を動かす。

実機 (Raspberry Pi 4):
  python3 raspi/run.py                    # config.yaml のとおり。普段は systemd (systemd/twin.service) から
  python3 raspi/run.py --exp balance_dr   # 方策を選ぶ

シミュレーション (Mac。実機の代わりに MuJoCo, 人の操作は twinpi/scenario.py の FULL):
  python raspi/run.py --sim               # 状態の移り変わりと結果を表示
  python raspi/run.py --sim --record      # learning/media/raspi_sim.mp4 に録画
"""
from __future__ import annotations

import argparse
import datetime
import math
import os
import pathlib
import signal
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from twinpi.config import load_config, policy_path, SIDES  # noqa: E402
from twinpi.controller import Controller, RealClock, run_loop  # noqa: E402
from twinpi.policy import NumpyPolicy  # noqa: E402


def realtime_setup():
    """できれば制御のスレッドを優先度の高いリアルタイムにし, CPU 3 に固定する (root か CAP_SYS_NICE が要る)。"""
    msgs = []
    try:
        os.sched_setaffinity(0, {3})
        msgs.append("CPU 3")
    except Exception:  # noqa: BLE001
        pass
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(50))
        msgs.append("SCHED_FIFO 50")
    except Exception:  # noqa: BLE001
        msgs.append("リアルタイム優先度なし")
    return ", ".join(msgs)


def run_real(cfg, policy):
    from twinpi.commands import UdpCommands
    from twinpi.gpio_io import open_gpio
    from twinpi.mks import open_links
    from twinpi.robot import Robot
    from twinpi.sensors import INA226, LSM6DSO32

    clock = RealClock()
    links, unknown = open_links(cfg["mks"]["ports"] or None)
    for u in unknown:
        print(f"[mks] {u.name}: side が R / L でない。tools/check_mks.py --set-side で書く")
    missing = [s for s in SIDES if s not in links]
    if missing:
        sys.exit(f"MKS が見つからない: {missing}")
    for link in links.values():
        link.clock = clock.now
    imu = LSM6DSO32(cfg["imu"]["bus"], cfg["imu"]["addr"])
    bat = None
    if cfg["battery"]["enabled"]:
        try:
            bat = INA226(cfg["imu"]["bus"], cfg["battery"]["addr"], cfg["battery"]["shunt_ohm"])
        except Exception as e:  # noqa: BLE001
            print("[battery] 読めない:", e)
    gpio = open_gpio()
    robot = Robot(cfg, policy.meta, links, imu, bat, gpio, clock)
    sources = [UdpCommands(cfg["commands"]["udp_port"])]
    if cfg["commands"].get("dualsense"):
        from twinpi.gamepad import DualSense
        try:
            sources.append(DualSense(cfg, policy.meta, clock=clock.now))
        except Exception as e:  # noqa: BLE001
            print("[dualsense] 使えない:", e)
    from twinpi.gamepad import MultiCommands
    cmds = MultiCommands(sources)
    ctrl = Controller(cfg, policy, robot, cmds, clock)
    print("[run]", realtime_setup(), "| policy:", policy.path, flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    try:
        run_loop(ctrl, clock, should_stop=lambda: stop["flag"], overrun_warn_ms=cfg["control"]["overrun_warn_ms"])
    finally:
        robot.close()
        cmds.close()
        if cfg["logging"]["enabled"]:
            name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".npz"
            p = ctrl.save_log(pathlib.Path(cfg["logging"]["dir"]).expanduser() / name)
            print("[run] log:", p, f"| {ctrl.n_steps} 周期, 3 ms を超えた周期 {ctrl.overruns}")


def run_sim(cfg, policy, record=False, duration=None, seed=0, verbose=True):
    """シミュレーションで FULL のシナリオを流す。結果の dict を返す。"""
    from twinpi.scenario import DRIVE, DRIVE_DURATION, FULL, FULL_DURATION, InjectCommands, Scenario
    from twinpi.sim import make_sim_robot

    tmp = tempfile.mkdtemp(prefix="twin_sim_")
    cfg = dict(cfg)
    cfg["calibration"] = dict(cfg["calibration"], file=os.path.join(tmp, "calib.yaml"))  # 実機の値は触らない
    robot, world, clock = make_sim_robot(cfg, policy.meta, seed=seed)
    cmds = InjectCommands()
    ctrl = Controller(cfg, policy, robot, cmds, clock, verbose=verbose)
    drive = "jump" in policy.meta.get("command_names", [])
    scen = Scenario(DRIVE if drive else FULL, world, robot.gpio.mock, cmds)
    duration = duration or (DRIVE_DURATION if drive else FULL_DURATION)

    renderer = cam = None
    frames, fps = [], 30
    if record:
        import mujoco
        renderer = mujoco.Renderer(world.m, 360, 480)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = world.base
        cam.distance, cam.elevation, cam.azimuth = 0.9, -20, 120
    t_frame = 0.0
    track = {"t": [], "state": [], "vx": [], "wz": [], "cmd": [], "tilt": [], "hip_err": [], "z": [], "h_cmd": [],
             "air": [], "jump": []}
    while world.t < duration:
        scen.apply(world.t, ctrl.state)
        s = ctrl.step()
        vb, wb = world.base_vel_body()
        true_hip = np.array([world.joint("hip_R")[0], world.joint("hip_L")[0]])
        track["t"].append(world.t)
        track["state"].append(ctrl.state)
        track["vx"].append(vb[0])
        track["wz"].append(wb[2])
        track["cmd"].append(ctrl.cmd.copy())
        track["tilt"].append(world.tilt())
        track["hip_err"].append(np.abs(s.hip_q - true_hip).max() if ctrl.state == "RUNNING" else np.nan)
        track["z"].append(world.base_height())
        track["h_cmd"].append(ctrl.h_cmd)
        track["air"].append(world.wheels_in_air())
        track["jump"].append(ctrl.jump_phase(world.t))
        if renderer is not None and world.t >= t_frame:
            t_frame += 1 / fps
            renderer.update_scene(world.d, cam)
            img = renderer.render().copy()
            frames.append(_overlay(img, world, ctrl))
        clock.sleep_until(_next_tick(world.t, ctrl.dt))

    st = np.array(track["state"])
    run = st == "RUNNING"
    cmd = np.array(track["cmd"])
    vx, wz = np.array(track["vx"]), np.array(track["wz"])
    tilt = np.array(track["tilt"])
    falls = sum(1 for e in ctrl.events if e[2] == "IDLE" and e[3].startswith("転倒"))
    res = {
        "events": ctrl.events,
        "running_s": round(float(run.sum() * ctrl.dt), 2),
        "falls": falls,
        "max_tilt_running_deg": round(float(np.degrees(tilt[run].max())), 1) if run.any() else None,
        "vx_err": round(float(np.abs(cmd[run, 0] - vx[run]).mean()), 3) if run.any() else None,
        "wz_err": round(float(np.abs(cmd[run, 1] - wz[run]).mean()), 3) if run.any() else None,
        "hip_err_running_rad": round(float(np.nanmax(track["hip_err"])), 4) if run.any() else None,
        "overruns": ctrl.overruns,
    }
    if drive:
        z, hc, air, jp = (np.array(track[k]) for k in ("z", "h_cmd", "air", "jump"))
        quiet = run & (jp == 0)
        res["height_err"] = round(float(np.abs(z[quiet] - hc[quiet]).mean()), 4) if quiet.any() else None
        # ジャンプごとの滞空時間と高さ
        starts = np.flatnonzero((jp[1:] > 0) & (jp[:-1] == 0)) + 1
        jumps = []
        for i in starts:
            w = slice(i, min(i + int(policy.meta["jump_window_s"] / ctrl.dt) + 1, len(jp)))
            jumps.append({"t": round(float(track["t"][i]), 2), "air_s": round(float(air[w].sum() * ctrl.dt), 3),
                          "gain_cm": round(float(100 * (z[w].max() - hc[i])), 1)})
        res["jumps"] = jumps
    if record and frames:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "learning" / "tools"))
        from media import save_video
        if drive:
            js = ", ".join(f"{j['air_s']:.2f} s / {j['gain_cm']} cm" for j in res["jumps"])
            save_video(f"raspi_sim_{policy.meta['exp']}", frames, fps,
                       {"policy": policy.meta["exp"], "engine": "mujoco", "knee_spring": policy.meta.get("knee_spring", True)},
                       note=f"Pi のコードを MuJoCo で動かした (DualSense と同じ指示: 走る, ハンドル, しゃがむ, 伸びる, "
                            f"ジャンプ)。転倒 {falls} 回, 車高誤差 {res['height_err']} m, ジャンプ (滞空 / 高さ): {js}")
        else:
            save_video("raspi_sim", frames, fps, {"policy": policy.meta["exp"], "engine": "mujoco"},
                       note=f"Pi のコードを MuJoCo で動かした (キャリブ, 開始, 指令, 押し, 緊急停止, 再開)。"
                            f"転倒 {falls} 回, 速度誤差 {res['vx_err']} m/s, 旋回誤差 {res['wz_err']} rad/s")
    return res, track


def _next_tick(t, dt):
    return (math.floor(t / dt + 1e-6) + 1) * dt


def _overlay(img, world, ctrl):
    import cv2
    img = np.ascontiguousarray(img)
    vb, wb = world.base_vel_body()
    jp = ctrl.jump_phase(world.t)
    lines = [f"t={world.t:5.1f}s  state={ctrl.state}  h_cmd={ctrl.h_cmd:.3f} z={world.base_height():.3f}"
             + ("  JUMP" if jp > 0 else "") + ("  AIR" if world.wheels_in_air() else ""),
             f"cmd vx={ctrl.cmd[0]:+.2f} wz={ctrl.cmd[1]:+.2f} | meas vx={vb[0]:+.2f} wz={wb[2]:+.2f}"
             f" | estop={'ON' if not world.power_ok else 'off'}"]
    for k, s in enumerate(lines):
        cv2.putText(img, s, (8, img.shape[0] - 30 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--exp", default=None, help="config.yaml の policy.exp を上書き")
    ap.add_argument("--sim", action="store_true", help="MuJoCo で動かす (Mac)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.exp:
        cfg["policy"]["exp"] = a.exp
    policy = NumpyPolicy(policy_path(cfg))
    if a.sim:
        res, _ = run_sim(cfg, policy, record=a.record, duration=a.duration, seed=a.seed)
        for k, v in res.items():
            if k != "events":
                print(f"  {k}: {v}")
    else:
        run_real(cfg, policy)


if __name__ == "__main__":
    main()
