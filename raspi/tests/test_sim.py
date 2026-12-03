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
    ev = [(0.0, "hold", None), (2.5, "udp", {"cmd": "start"})]   # キャリブしていない
    ctrl, world, _ = _sim(cfg, policy, ev, 3.0)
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
