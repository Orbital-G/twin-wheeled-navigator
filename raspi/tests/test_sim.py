"""Pi のコードを MuJoCo で通しで動かすテスト (Mac。mujoco が要る)。

実機と同じ controller / robot / mks / protocol を使い, MKS のファームの動きは sim.FakeMks が真似る。
"""
import copy
import pathlib
import sys
import tempfile

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from twinpi import protocol as P  # noqa: E402
from twinpi.config import load_config, policy_path  # noqa: E402
from twinpi.controller import Controller  # noqa: E402
from twinpi.policy import NumpyPolicy  # noqa: E402
from twinpi.scenario import InjectCommands, Scenario  # noqa: E402
from twinpi.sim import make_sim_robot  # noqa: E402

import run  # noqa: E402  raspi/run.py


@pytest.fixture(scope="module")
def setup():
    cfg = load_config()
    policy = NumpyPolicy(policy_path(cfg))
    return cfg, policy


def _cfg_tmp(cfg):
    c = copy.deepcopy(cfg)
    c["calibration"]["file"] = str(pathlib.Path(tempfile.mkdtemp()) / "calib.yaml")
    return c


def _sim(cfg, policy, events, duration, true_sign=None, seed=0):
    robot, world, clock = make_sim_robot(cfg, policy.meta, seed=seed, true_sign=true_sign)
    cmds = InjectCommands()
    ctrl = Controller(cfg, policy, robot, cmds, clock, verbose=False)
    scen = Scenario(events, world, robot.gpio.mock, cmds)
    hist = []
    while world.t < duration:
        scen.apply(world.t, ctrl.state)
        ctrl.step()
        hist.append((world.t, ctrl.state, world.tilt(), [f.tau[:] for f in world.mks.values()]))
        clock.sleep_until(run._next_tick(world.t, ctrl.dt))
    return ctrl, world, hist


def test_full_scenario(setup):
    """キャリブ → 開始 → 指令 → 押し → 緊急停止 → 解除 (動かない) → PC から開始 → 停止。転ばない。"""
    cfg, policy = setup
    res, track = run.run_sim(_cfg_tmp(cfg), policy, verbose=False)
    seq = [e[2] for e in res["events"]]
    assert seq == ["NEED_CALIB", "IDLE", "RUNNING", "ESTOP", "IDLE", "RUNNING", "IDLE"], res["events"]
    assert res["falls"] == 0
    assert res["max_tilt_running_deg"] < 25
    assert res["hip_err_running_rad"] < 0.05     # キャリブで求めた股関節の角度が本当の角度と合う
    assert res["vx_err"] < 0.12 and res["wz_err"] < 0.25
    # 緊急停止を解除しただけでは動き出さない (IDLE のまま, PC の start まで)
    t_estop_off = 29.0
    st = np.array(track["state"])
    t = np.array(track["t"])
    assert not np.any(st[(t > t_estop_off) & (t < 31.0)] == "RUNNING")


def test_start_refused_when_tilted_or_uncalibrated(setup):
    cfg, policy = setup
    cfg = _cfg_tmp(cfg)
    # キャリブしていない。持った直後は膝のばねで脚が揺れて, ジャイロのずれを測り終えるのは 3 s ほど
    ev = [(0.0, "hold", None), (3.5, "udp", {"cmd": "start"})]
    ctrl, world, _ = _sim(cfg, policy, ev, 4.0)
    assert ctrl.state == "NEED_CALIB"
    assert any("キャリブ" in r.get("msg", "") for r in ctrl.commands.replies)
    # キャリブしてから傾けて持つ → 開始できない
    ev = [(0.0, "hold", None), (2.6, "hip_push", 0.6), (3.0, "btn_down", None), (6.2, "btn_up", None),
          (6.3, "hip_push", 0.0), (6.5, "udp", {"cmd": "start"})]
    robot, world, clock = make_sim_robot(cfg, policy.meta)
    cmds = InjectCommands()
    ctrl = Controller(cfg, policy, robot, cmds, clock, verbose=False)
    world.reset(tilt=0.5)                       # 前に 29 deg 傾けて持つ
    world.hold_pose = (world.d.qpos[:3].copy(), world.d.qpos[3:7].copy())
    scen = Scenario(ev, world, robot.gpio.mock, cmds)
    scen.ev = [e for e in scen.ev if e[1] != "hold"]  # 傾けた姿勢のまま持つ
    while world.t < 7.0:
        scen.apply(world.t, ctrl.state)
        ctrl.step()
        clock.sleep_until(run._next_tick(world.t, ctrl.dt))
    assert ctrl.state == "IDLE"
    assert any("傾きすぎ" in r.get("msg", "") for r in cmds.replies)


def test_wrong_wheel_sign_stops_safely(setup):
    """config の車輪の向きが実機と逆だと転ぶが, 転倒を検出してモータを切る。"""
    cfg, policy = setup
    cfg = _cfg_tmp(cfg)
    true_sign = {"R": (1, -1), "L": (-1, 1)}  # 実機の車輪の向きが config (R +1, L -1) と逆
    ev = [(0.0, "hold", None), (2.6, "hip_push", 0.6), (3.0, "btn_down", None), (6.2, "btn_up", None),
          (6.3, "hip_push", 0.0), (7.0, "udp", {"cmd": "start"}), (7.1, "release", None)]
    ctrl, world, hist = _sim(cfg, policy, ev, 10.0, true_sign=true_sign)
    falls = [e for e in ctrl.events if e[2] == "IDLE" and e[3].startswith("転倒")]
    assert falls, ctrl.events
    t_fall = falls[0][0]
    # 転倒を検出した後はトルクを出していない
    after = [h for h in hist if h[0] > t_fall + 0.02]
    assert after and all(abs(x) < 1e-9 for h in after for taus in h[3] for x in taus)


def test_mks_watchdog_cuts_torque(setup):
    """Pi が止まって指令が来なくなったら MKS は watchdog_ms でモータを切る。"""
    cfg, policy = setup
    cfg = _cfg_tmp(cfg)
    ev = [(0.0, "hold", None), (2.6, "hip_push", 0.6), (3.0, "btn_down", None), (6.2, "btn_up", None),
          (6.3, "hip_push", 0.0), (7.0, "udp", {"cmd": "start"}), (7.1, "release", None)]
    ctrl, world, _ = _sim(cfg, policy, ev, 8.0)
    assert ctrl.state == "RUNNING"
    world.advance_to(world.t + 0.1)  # Pi が 100 ms 止まった
    for f in world.mks.values():
        assert f.flags & P.F_WATCHDOG
        assert f.enable == 0 and all(abs(x) < 1e-9 for x in f.tau)


def test_drive_scenario():
    """drive の方策 (車高とジャンプ): 走る, ハンドル, しゃがむ, 伸びる, ジャンプ 3 回。転ばずに跳ぶ。"""
    cfg = load_config()
    cfg["policy"]["exp"] = "drive"
    cfg["mks"]["hip"]["i_max"] = 12.0   # ジャンプは 12 A 要る (V1.0 で R20, R26 を 2 mΩ に替えた時)。MKS V2.0 の 3 A では跳べない
    path = policy_path(cfg)
    if not path.exists():
        pytest.skip("learning/results/drive/policy.npz が無い")
    policy = NumpyPolicy(path)
    res, track = run.run_sim(_cfg_tmp(cfg), policy, verbose=False)
    seq = [e[2] for e in res["events"]]
    assert seq == ["NEED_CALIB", "IDLE", "RUNNING", "IDLE"], res["events"]   # 途中で FAULT や転倒で止まらない
    assert res["falls"] == 0
    assert res["height_err"] < 0.015
    assert len(res["jumps"]) == 3
    assert all(j["air_s"] > 0.03 for j in res["jumps"]), res["jumps"]   # 3 回とも両輪が浮く


def test_dualsense_commands_reach_policy(setup):
    """DualSense の指示 (h, jump) が方策の指令になる。車高はゆっくり変わり, ジャンプの合図は 1 → 0 へ減る。"""
    cfg, _ = setup
    meta = {"command_names": ["vx", "wz", "height", "jump"], "command_offset": [0, 0, 0.173, 0],
            "nominal_height": 0.173, "height_range": [0.135, 0.195], "jump_window_s": 0.7, "jump_min_gap_s": 0.8}
    c = Controller.__new__(Controller)      # 方策も MKS も要らない部分だけを試す
    c.meta, c.c = meta, cfg["control"]
    c.cmd_names, c.h_nom, c.h_range = meta["command_names"], 0.173, meta["height_range"]
    c.h_target = c.h_cmd = 0.173
    c.jump_window, c.jump_gap, c.t_jump = 0.7, 0.8, -1e9
    c.cmd = np.zeros(2)
    c.cmd_target = np.zeros(2)
    c.cmd_rate = np.array([1.0, 4.0])
    c.t_cmd = 0.0
    c.h_target = 0.14
    for k in range(100):                      # 0.1 s ごとに指示が来る (タイムアウトしない)
        c.t_cmd = k * 0.01
        c._update_command(k * 0.01, 0.01)
    assert abs(c.h_cmd - 0.14) < 1e-9         # 0.15 m/s なので 0.033 m は 0.22 s で届く
    c.t_jump = 1.0
    v = c.command_vector(1.35)
    assert abs(v[3] - 0.5) < 1e-9 and v[2] == c.h_cmd
    assert c.command_vector(1.71)[3] == 0.0
