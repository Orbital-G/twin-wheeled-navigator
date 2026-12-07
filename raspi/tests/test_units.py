"""部品ごとのテスト (Mac でも Pi でも動く。numpy と PyYAML だけ)。  python -m pytest raspi/tests"""
import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from twinpi import protocol as P  # noqa: E402
from twinpi.attitude import Mahony  # noqa: E402
from twinpi.config import hip_window_lo, hip_zero_from_ref, joint_from_raw  # noqa: E402
from twinpi.gpio_io import Button  # noqa: E402

FW = pathlib.Path(__file__).resolve().parents[2] / "firmware/mks_esp32_foc/src/protocol.h"


def test_crc_check_value():
    assert P.crc16(b"123456789") == 0x29B1  # CRC-16/CCITT-FALSE


def test_sizes_match_firmware():
    """protocol.h の static_assert と同じ大きさ (Python と C で形が揃っている)。"""
    h = FW.read_text()
    assert "sizeof(MotorConfig) == 34" in h and P._CFG_M.size == 34
    assert "sizeof(CommandPayload) == 35" in h and P._CMD_HEAD.size + 2 * P._CMD_M.size == 35
    assert "sizeof(StatePayload) == 55" in h and P._STATE_HEAD.size + 2 * P._STATE_M.size == 55
    assert f"#define PROTOCOL_VERSION {P.PROTOCOL_VERSION}" in h
    for name in ["T_HELLO", "T_CONFIG", "T_COMMAND", "T_SET_SIDE", "T_REBOOT", "T_CLEAR_ALIGN", "T_INFO",
                 "T_STATE", "T_LOG"]:
        assert f"{name} = 0x{getattr(P, name):02X}" in h, name
    for name in ["F_CONFIGURED", "F_ENABLED", "F_WATCHDOG", "F_SENSOR_ERR", "F_DRIVER_ERR", "F_OVERCURRENT",
                 "F_NO_POWER"]:
        bit = int(math.log2(getattr(P, name)))
        assert f"{name} = 1 << {bit}" in h, name


def test_roundtrip_and_parser():
    st = P.State(7, 0xDEADBEEF, 123456, P.F_CONFIGURED | P.F_ENABLED, 15.5,
                 [P.MotorState(0.1, -0.2, 3.0, 1.5, 0.3), P.MotorState(1, 2, 3, 4, 5)])
    cmd = P.pack_command(9, 3, [P.MotorCommand(0.2, 8, 0.3, 0), P.MotorCommand(0.1, 0, 0, 0)])
    cfg = P.pack_config([P.MotorConfig(1, -1, 5, 0.03, 10, 1.2, 1.0, -0.5, 0.002, 1.0), P.MotorConfig()], 250, 50)
    stream = b"\x00garbage\xA5" + P.pack_state(st) + b"\xA5\x5A\x82" + cmd + cfg
    bad = bytearray(P.pack_state(st))
    bad[10] ^= 0xFF  # CRC が合わないフレーム
    stream += bytes(bad) + P.pack_info(P.Info(1, 1, "R", 5, 0))
    p = P.Parser()
    frames = []
    for i in range(0, len(stream), 7):  # 細切れに届いても組み立てられる
        frames += p.feed(stream[i:i + 7])
    types = [t for t, _ in frames]
    assert types == [P.T_STATE, P.T_COMMAND, P.T_CONFIG, P.T_INFO]
    assert p.crc_errors >= 1
    s2 = P.unpack_state(frames[0][1])
    assert s2.boot_id == st.boot_id and s2.flags == st.flags
    assert np.allclose([s2.motors[0].q, s2.motors[1].tau], [0.1, 5])
    seq, en, cmds = P.unpack_command(frames[1][1])
    assert seq == 9 and en == 3 and abs(cmds[0].kd - 0.3) < 1e-6
    ms, hz, wd = P.unpack_config(frames[2][1])
    assert ms[0].sign == -1 and hz == 250 and wd == 50 and ms[0].gear == 5 and ms[0].sensor_gear == 1
    assert P.unpack_info(frames[3][1]).side == "R"


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("gear, lo, hi", [(1.0, -0.3931, 1.3090),    # v0.15: センサが出力側, 可動域 1.70 rad
                                          (5.0, -0.4712, 0.6981)])   # v0.10: センサがモータ軸 (窓で決める)
def test_hip_calibration_recovers_angle(sign, gear, lo, hi):
    """キャリブ (止まり = 可動域の上の端で押さえた時の生の値) から, 可動域のどの角度でも関節角が一つに決まる。"""
    rng = np.random.default_rng(1)
    win_lo = hip_window_lo((lo, hi), gear)
    for _ in range(50):
        true_zero = rng.uniform(0, 2 * math.pi)            # エンコーダの取り付けのずれ
        raw_of = lambda q: (true_zero + sign * gear * q) % (2 * math.pi)  # noqa: E731
        zero = hip_zero_from_ref(raw_of(hi), sign, gear, hi)
        for q in np.linspace(lo - 0.03, hi + 0.03, 25):
            assert abs(joint_from_raw(raw_of(q), zero, sign, gear, win_lo) - q) < 1e-9


def test_window_too_narrow():
    with pytest.raises(ValueError):
        hip_window_lo((-0.3931, 1.3090), 5.0)  # v0.15 の可動域 1.70 rad はセンサがモータ軸だと決まらない


def test_mahony_static_tilt():
    """静止して前に 20 deg 傾けた時の加速度から, 重力の向きが合う。"""
    th = math.radians(20)
    g_body = np.array([math.sin(th), 0, -math.cos(th)])   # 前に倒すと grav_x が +
    acc = -g_body * 9.81                                    # 加速度計は重力の逆向き (比力)
    m = Mahony(kp=2.0, ki=0.0)
    m.reset_from_acc(np.array([0, 0, 9.81]))                # 立った姿勢から始めて
    for _ in range(1000):                                   # 10 s で追いつく
        m.update(np.zeros(3), acc, 0.01)
    assert np.allclose(m.gravity(), g_body, atol=1e-3)
    assert abs(m.tilt() - th) < 1e-3


def test_mahony_gyro_integration():
    """ジャイロだけで回した時 (加速度は使えない大きさ) に, 胴体の y 軸まわりに 0.3 rad 回れば grav_x = sin(0.3)。"""
    m = Mahony(kp=1.0, ki=0.0)
    m.reset_from_acc(np.array([0, 0, 9.81]))
    for _ in range(100):
        m.update(np.array([0, 0.3, 0]), np.array([0, 0, 30.0]), 0.01)  # |acc| = 3 g → 使わない
    assert abs(m.gravity()[0] - math.sin(0.3)) < 2e-3


def test_button():
    pressed = {"v": False}
    b = Button(lambda: pressed["v"], long_s=3.0)
    assert b.poll(0.0) is None
    pressed["v"] = True
    assert b.poll(1.0) is None
    pressed["v"] = False
    assert b.poll(1.2) == "short"
    pressed["v"] = True
    b.poll(2.0)
    assert b.poll(5.1) == "long"
    pressed["v"] = False
    assert b.poll(6.0) is None  # 長押しの後で離しても short にはならない


def test_dualsense_mapping():
    from twinpi.config import load_config
    from twinpi import gamepad as G
    cfg = load_config()
    meta = {"command_ranges": {"lin_vel_x": [-0.6, 0.6], "yaw_rate": [-2.0, 2.0]},
            "command_names": ["vx", "wz", "height", "jump"], "nominal_height": 0.173, "height_range": [0.135, 0.195]}
    m = G.DualSenseMapper(cfg, meta)
    c = m.command()
    assert c == {"vx": 0.0, "wz": 0.0, "h": 0.173}          # 何も触っていない
    m.handle(G.EV_ABS, G.ABS_Y, 0)                           # 左スティックを右上いっぱい (斜め)
    m.handle(G.EV_ABS, G.ABS_X, 255)
    m.handle(G.EV_ABS, G.ABS_RX, 0)                          # 右スティックは何をしても効かない (壊れていてもよい)
    m.handle(G.EV_ABS, G.ABS_RY, 0)
    c = m.command()
    assert abs(c["vx"] - 0.3) < 1e-6 and abs(c["wz"] + 1.0) < 1e-6   # R1 を押していないので半分
    m.handle(G.EV_KEY, G.BTN_TR, 1)
    c = m.command()
    assert abs(c["vx"] - 0.6) < 1e-6 and abs(c["wz"] + 2.0) < 1e-6
    m.handle(G.EV_ABS, G.ABS_Y, 131)                         # 遊びの中は 0
    assert m.command()["vx"] == 0.0
    m.handle(G.EV_ABS, G.ABS_Z, 255)                         # L2 を引き切るとしゃがみ切る
    assert abs(m.command()["h"] - 0.135) < 1e-6
    m.handle(G.EV_ABS, G.ABS_Z, 0)
    for _ in range(10):                                      # 十字 ↑ で車高を上げる (上限で止まる)
        m.handle(G.EV_ABS, G.ABS_HAT0Y, -1)
        m.handle(G.EV_ABS, G.ABS_HAT0Y, 0)
    assert abs(m.command()["h"] - 0.195) < 1e-6
    m.handle(G.EV_KEY, G.BTN_TL, 1)                          # L1 で立ち姿勢の高さに戻る
    m.handle(G.EV_KEY, G.BTN_TL, 0)
    assert abs(m.command()["h"] - 0.173) < 1e-6
    for code, want in [(G.BTN_SOUTH, [{"jump": 1}]), (G.BTN_START, [{"cmd": "toggle"}]), (G.BTN_EAST, [])]:
        m.handle(G.EV_KEY, code, 1)                          # ○ は何もしない (開始と停止は OPTIONS だけ)
        m.handle(G.EV_KEY, code, 0)
        assert m.take_events() == want
    # 車高とジャンプが無い方策 (balance) では h を送らず, × は何もしない
    m2 = G.DualSenseMapper(cfg, {"command_ranges": meta["command_ranges"], "command_names": ["vx", "wz"]})
    assert "h" not in m2.command()
    m2.handle(G.EV_KEY, G.BTN_SOUTH, 1)
    assert m2.take_events() == []
