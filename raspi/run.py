"""TWIN を動かす。

実機 (Raspberry Pi 4):
  python3 raspi/run.py                    # config.yaml のとおり。普段は systemd (systemd/twin.service) から
  python3 raspi/run.py --exp balance_dr   # 方策を選ぶ

シミュレーション (Mac。実機の代わりに MuJoCo, 人の操作は twinpi/scenario.py の FULL):
  python raspi/run.py --sim               # 状態の移り変わりと結果を表示
  python raspi/run.py --sim --record      # learning/media/raspi_sim.mp4 に録画

自律走行 (上位の方策 + AprilTag, config.yaml の nav):
  python3 raspi/run.py --nav              # 実機。カメラを開き, {"cmd": "nav"} か DualSense の △ で始める / やめる
  python raspi/run.py --sim --nav --record   # MuJoCo にコースとタグを置き, 顔のカメラの画像からタグを探して走る

PS5 のコントローラでシミュレーションを動かす (Mac, 発表会のデモ。操作は twinpi/sim_pad.py):
  python raspi/run.py --sim --pad              # 方策は drive_smooth (--exp で変える)
  python raspi/run.py --sim --pad --nav        # コースを置き, △ で自律走行
  python raspi/run.py --sim --pad --no-look    # 右スティック (見る向き) を使わない (壊れたコントローラ用)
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
from twinpi.config import ROOT, load_config, policy_path, SIDES  # noqa: E402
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


def load_nav(cfg):
    """上位の方策を読み, 下位の方策を その meta の low_level にそろえる。(cfg, 下位, 上位) を返す。"""
    nav_pol = NumpyPolicy(ROOT / "learning" / "results" / cfg["nav"]["exp"] / "policy.npz")
    cfg["policy"]["exp"] = nav_pol.meta["low_level"]
    return cfg, NumpyPolicy(policy_path(cfg)), nav_pol


def run_real(cfg, policy, nav_pol=None):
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
    if cfg["battery"]["enabled"] and cfg["battery"].get("source", "ina226") == "ina226":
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
    nav = None
    if nav_pol is not None:
        from twinpi.nav import Navigator
        from twinpi.tags import PiTagCamera
        nav = Navigator(nav_pol, cfg["nav"], camera=PiTagCamera(cfg["nav"], nav_pol.meta["camera"]))
    ctrl = Controller(cfg, policy, robot, cmds, clock, nav=nav)
    print("[run]", realtime_setup(), "| policy:", policy.path, "| nav:", None if nav_pol is None else nav_pol.path,
          flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    try:
        run_loop(ctrl, clock, should_stop=lambda: stop["flag"], overrun_warn_ms=cfg["control"]["overrun_warn_ms"])
    finally:
        robot.close()
        cmds.close()
        if nav is not None:
            nav.camera.close()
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


def run_sim_nav(cfg, policy, nav_pol, record=False, duration=None, seed=0, verbose=True, course=None):
    """シミュレーションで自律走行: コースとタグを置き, 顔のカメラの画像 → タグの検出 → 上位の方策 → 下位の方策。"""
    from twinpi.nav import Navigator
    from twinpi.scenario import NAV, NAV_DURATION, InjectCommands, Scenario
    from twinpi.sim import make_sim_robot
    from twinpi.sim_course import COURSE, SimTagCamera

    course = course or COURSE
    tmp = tempfile.mkdtemp(prefix="twin_sim_")
    cfg = dict(cfg)
    cfg["calibration"] = dict(cfg["calibration"], file=os.path.join(tmp, "calib.yaml"))
    robot, world, clock = make_sim_robot(cfg, policy.meta, seed=seed, course=course)
    # タグの並びはシミュレーションのコースのもの (config.yaml の course は実物のコース用)
    nav_cfg = dict(cfg["nav"], course=world.course.nav_course, tag_size=course["tag_size"],
                   camera=dict(cfg["nav"].get("camera") or {}, pitch_deg=0.0))
    camera = SimTagCamera(world, course["tag_size"])
    nav = Navigator(nav_pol, nav_cfg, camera=camera)
    cmds = InjectCommands()
    ctrl = Controller(cfg, policy, robot, cmds, clock, verbose=verbose, nav=nav)
    scen = Scenario(NAV, world, robot.gpio.mock, cmds)
    duration = duration or NAV_DURATION
    cx = world.course.cross_x

    renderer = cam = None
    frames, fps = [], 30
    if record:
        import mujoco
        renderer = mujoco.Renderer(world.m, 360, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = world.base
        cam.distance, cam.elevation, cam.azimuth = 1.3, -18, 125
    t_frame = 0.0
    true_cross, hits, track = [], 0, {"t": [], "xy": [], "gate": [], "est": [], "true": []}
    was_hit = False
    t_end = None
    while world.t < duration:
        scen.apply(world.t, ctrl.state)
        ctrl.step()
        p = world.base_pos()
        k = len(true_cross)
        if k < len(cx) and p[0] > cx[k]:
            true_cross.append(round(world.t, 2))
        h = world.hurdle_contact()
        hits += int(h and not was_hit)
        was_hit = h
        if nav.tracker.finished and t_end is None:
            t_end = world.t
        if t_end is not None and world.t > t_end + 2.0:
            break
        if ctrl.state == "RUNNING" and nav.active:
            rel = nav.tracker.relative(nav.odom.pose())
            g = min(nav.tracker.target, len(cx) - 1)
            yaw = math.atan2(*world.d.xmat[world.base].reshape(3, 3)[[1, 0], 0])
            dx, dy = world.course.gate_x[g] - p[0], -p[1]
            track["t"].append(world.t)
            track["xy"].append(p[:2].copy())
            track["gate"].append(nav.tracker.target)
            track["est"].append(rel[:2] if rel is not None else np.full(2, np.nan))
            track["true"].append([math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy])
        if renderer is not None and world.t >= t_frame:
            t_frame += 1 / fps
            renderer.update_scene(world.d, cam)
            frames.append(_overlay_nav(renderer.render().copy(), world, ctrl, nav, camera))
        clock.sleep_until(_next_tick(world.t, ctrl.dt))

    falls = sum(1 for e in ctrl.events if e[2] == "IDLE" and e[3].startswith("転倒"))
    est, true = np.array(track["est"]), np.array(track["true"])
    ok = np.isfinite(est[:, 0]) if len(est) else np.zeros(0, bool)
    res = {
        "events": ctrl.events,
        "gates_nav": nav.tracker.target,                 # Pi が数えた越えた関門
        "gates_true": len(true_cross),                   # 本当に越えた関門 (胴体の x)
        "true_cross_t": true_cross,
        "nav_cross_t": [round(t, 2) for t, _ in nav.tracker.crossed],
        "finished_t": None if t_end is None else round(t_end, 2),
        "hurdle_hits": hits,
        "falls": falls,
        "est_err_m": round(float(np.linalg.norm(est[ok] - true[ok], axis=1).mean()), 3) if ok.any() else None,
        "overruns": ctrl.overruns,
    }
    if record and frames:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "learning" / "tools"))
        from media import save_video
        save_video(f"raspi_sim_{nav_pol.meta['exp']}", frames, fps,
                   {"policy": f"{nav_pol.meta['exp']} + {policy.meta['exp']}", "engine": "mujoco", "camera": "rendered"},
                   note=f"Pi のコードを MuJoCo で動かした自律走行。顔のカメラの画像 (MuJoCo で描いた AprilTag) を Pi と同じ検出に通し, "
                        f"上位の方策 → 下位の方策。越えた関門 {res['gates_true']}/4 (Pi の数え {res['gates_nav']}), "
                        f"ハードルに当たった {hits} 回, 転倒 {falls} 回, 関門の推定の誤差 {res['est_err_m']} m")
    return res, track


def _overlay_nav(img, world, ctrl, nav, camera):
    import cv2
    img = np.ascontiguousarray(img)
    if camera.last_img is not None:   # 右上に顔のカメラ (見つけたタグに枠)
        v = cv2.resize(np.ascontiguousarray(camera.last_img), (192, 144))
        for tg in camera.last_tags:
            uv = camera.K @ tg.t
            u, w_ = int(uv[0] / uv[2] * 192 / 640), int(uv[1] / uv[2] * 144 / 480)
            cv2.circle(v, (u, w_), 7, (0, 255, 0), 2)
            cv2.putText(v, str(tg.id), (u + 8, w_), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        img[6:150, -198:-6] = v
    gates = ["hurdle1", "hurdle2", "slope", "jump", "done"]
    tr = nav.tracker
    rel = tr.relative(nav.odom.pose())
    lines = [f"t={world.t:5.1f}s  {ctrl.state}  nav={'on' if nav.active else 'off'}  target={gates[min(tr.target, 4)]}"
             + ("  JUMP" if ctrl.jump_phase(world.t) > 0 else "") + ("  HIT" if world.hurdle_contact() else ""),
             f"cmd vx={ctrl.cmd[0]:+.2f} wz={ctrl.cmd[1]:+.2f} h={ctrl.h_cmd:.3f}"
             + ("" if rel is None else f" | gate est x={rel[0]:+.2f} y={rel[1]:+.2f}")]
    for k, s in enumerate(lines):
        cv2.putText(img, s, (8, img.shape[0] - 30 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return img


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
    ap.add_argument("--nav", action="store_true", help="自律走行 (config.yaml の nav)")
    ap.add_argument("--pad", action="store_true", help="--sim を PS5 のコントローラで実時間で動かす (窓に映す)")
    ap.add_argument("--fullscreen", action="store_true", help="--pad の窓を全画面に (F キーでも切り替え)")
    ap.add_argument("--no-look", action="store_true", help="--pad で右スティック (見る向き) を使わない (壊れたコントローラ用)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.exp:
        cfg["policy"]["exp"] = a.exp
    elif a.pad and not a.nav:
        cfg["policy"]["exp"] = "drive_smooth"
    nav_pol = None
    if a.nav:
        cfg, policy, nav_pol = load_nav(cfg)
    else:
        policy = NumpyPolicy(policy_path(cfg))
    if a.sim and a.pad:
        from twinpi.sim_pad import run_sim_pad
        run_sim_pad(cfg, policy, nav_pol, seed=a.seed, fullscreen=a.fullscreen, look=not a.no_look)
    elif a.sim:
        if nav_pol is not None:
            res, _ = run_sim_nav(cfg, policy, nav_pol, record=a.record, duration=a.duration, seed=a.seed)
        else:
            res, _ = run_sim(cfg, policy, record=a.record, duration=a.duration, seed=a.seed)
        for k, v in res.items():
            if k != "events":
                print(f"  {k}: {v}")
    else:
        run_real(cfg, policy, nav_pol)


if __name__ == "__main__":
    main()
