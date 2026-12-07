"""Pi と MKS ESP32 FOC の間の通信 (USB シリアル, 921600 bps)。

ファームウェア側の定義は firmware/mks_esp32_foc/src/protocol.h。**両方を同時に直すこと** (PROTOCOL_VERSION を上げる)。

フレーム:  0xA5 0x5A | type (u8) | len (u8) | payload (len バイト) | crc16 (u16, type から payload まで)
数値はすべてリトルエンディアン。CRC は CRC-16/CCITT-FALSE (多項式 0x1021, 初期値 0xFFFF)。

モータの番号: 0 = 股関節 (MKS の J4, 5010 + 5:1), 1 = 車輪 (J5, GM3506)。
角度・角速度・トルクはすべて「関節側」で, 符号と原点は学習のモデルと同じにしてファームが変換する
(sign, gear, zero は CONFIG で Pi から送る。Pi が持っているキャリブレーションの値)。
"""
from __future__ import annotations

import binascii
import struct
from dataclasses import dataclass, field

PROTOCOL_VERSION = 2
SYNC = b"\xA5\x5A"
BAUD = 921600

# Pi → MKS
T_HELLO = 0x01      # 空。MKS は INFO を返す
T_CONFIG = 0x02     # モータごとの設定と, 送り返しの周期, ウォッチドッグ
T_COMMAND = 0x03    # 100 Hz。目標と PD のゲイン
T_SET_SIDE = 0x04   # u8 'R' or 'L'。MKS の不揮発メモリに保存 (どちらの脚の MKS か)
T_REBOOT = 0x05     # 空
T_CLEAR_ALIGN = 0x06  # 空。保存したモータの電気角の原点を消す (次の起動でモータを少し回して測り直す)
# MKS → Pi
T_INFO = 0x81
T_STATE = 0x82
T_LOG = 0x83        # 文字列 (デバッグ用)

MODE_OFF, MODE_PD, MODE_TORQUE = 0, 1, 2

# 状態のフラグ (STATE.flags)
F_CONFIGURED = 1 << 0     # CONFIG を受け取った (MKS が再起動すると 0 に戻る)
F_ENABLED = 1 << 1        # モータに電流を流している
F_WATCHDOG = 1 << 2       # COMMAND が watchdog_ms 来なかったので止めた
F_SENSOR_ERR = 1 << 3     # エンコーダが読めない / 値が飛んだ
F_DRIVER_ERR = 1 << 4     # 初期化 (initFOC) に失敗した
F_OVERCURRENT = 1 << 5    # 電流が i_max を大きく超えた
F_NO_POWER = 1 << 6       # モータの電源電圧が無い (緊急停止で切れている)

# 1 モータ分の CONFIG: mode, sign, gear, kt, i_max, tau_max, zero, win_lo, vel_tf, sensor_gear (v2)
_CFG_M = struct.Struct("<Bb8f")
_CFG_TAIL = struct.Struct("<HH")            # stream_hz, watchdog_ms
# 1 モータ分の COMMAND: target, kp, kd, tau_ff
_CMD_HEAD = struct.Struct("<HB")            # seq, enable (bit0 = モータ 0, bit1 = モータ 1)
_CMD_M = struct.Struct("<4f")
_INFO = struct.Struct("<HHcIB")             # protocol, fw_version, side, boot_id, flags
_STATE_HEAD = struct.Struct("<HIIBf")       # seq_echo, boot_id, t_us, flags, vbus
_STATE_M = struct.Struct("<5f")             # q, dq, raw, iq, tau


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (binascii.crc_hqx は多項式 0x1021 の C 実装)。"""
    return binascii.crc_hqx(data, 0xFFFF)


def frame(ptype: int, payload: bytes = b"") -> bytes:
    body = bytes([ptype, len(payload)]) + payload
    return SYNC + body + struct.pack("<H", crc16(body))


@dataclass
class MotorConfig:
    mode: int = MODE_OFF
    sign: int = 1          # +1 / -1: モータの向き → 関節の向き
    gear: float = 1.0      # モータの回転 / 関節の回転
    kt: float = 0.05       # モータのトルク定数 N·m/A (モータ側)
    i_max: float = 5.0     # A (モータ側の電流の上限)
    tau_max: float = 1.0   # N·m (関節側のトルクの上限)
    zero: float = 0.0      # 関節 0 rad の時のエンコーダの値 (rad, 0〜2π)
    win_lo: float = -3.14  # 起動した時の関節角の決め方: [win_lo, win_lo + 2π/sensor_gear) に入る値を選ぶ
    vel_tf: float = 0.002  # 角速度の一次遅れフィルタの時定数 (s)
    sensor_gear: float = 1.0  # センサの回転 / 関節の回転。角度の換算に使う (トルクの換算は gear)。股関節は v0.14 から 1


@dataclass
class MotorCommand:
    target: float = 0.0    # MODE_PD: 関節角 rad, MODE_TORQUE: 関節トルク N·m
    kp: float = 0.0        # N·m/rad (関節側)
    kd: float = 0.0        # N·m·s/rad
    tau_ff: float = 0.0    # N·m (足し込むトルク)


@dataclass
class MotorState:
    q: float = 0.0         # 関節角 rad
    dq: float = 0.0        # 関節角速度 rad/s
    raw: float = 0.0       # エンコーダの生の値 rad (0〜2π, キャリブ用)
    iq: float = 0.0        # 測った q 軸電流 A
    tau: float = 0.0       # 出している関節トルク (指令) N·m


@dataclass
class State:
    seq_echo: int = 0
    boot_id: int = 0
    t_us: int = 0
    flags: int = 0
    vbus: float = 0.0
    motors: list = field(default_factory=lambda: [MotorState(), MotorState()])


@dataclass
class Info:
    protocol: int = 0
    fw_version: int = 0
    side: str = "?"
    boot_id: int = 0
    flags: int = 0


def pack_config(motors, stream_hz=250, watchdog_ms=50) -> bytes:
    p = b"".join(_CFG_M.pack(m.mode, m.sign, m.gear, m.kt, m.i_max, m.tau_max, m.zero, m.win_lo, m.vel_tf,
                             m.sensor_gear)
                 for m in motors)
    return frame(T_CONFIG, p + _CFG_TAIL.pack(stream_hz, watchdog_ms))


def unpack_config(p: bytes):
    n = _CFG_M.size
    ms = [MotorConfig(*_CFG_M.unpack_from(p, i * n)) for i in range(2)]
    hz, wd = _CFG_TAIL.unpack_from(p, 2 * n)
    return ms, hz, wd


def pack_command(seq, enable_mask, cmds) -> bytes:
    p = _CMD_HEAD.pack(seq & 0xFFFF, enable_mask) + b"".join(
        _CMD_M.pack(c.target, c.kp, c.kd, c.tau_ff) for c in cmds)
    return frame(T_COMMAND, p)


def unpack_command(p: bytes):
    seq, en = _CMD_HEAD.unpack_from(p, 0)
    cmds = [MotorCommand(*_CMD_M.unpack_from(p, _CMD_HEAD.size + i * _CMD_M.size)) for i in range(2)]
    return seq, en, cmds


def pack_state(st: State) -> bytes:
    p = _STATE_HEAD.pack(st.seq_echo & 0xFFFF, st.boot_id, st.t_us & 0xFFFFFFFF, st.flags, st.vbus) + b"".join(
        _STATE_M.pack(m.q, m.dq, m.raw, m.iq, m.tau) for m in st.motors)
    return frame(T_STATE, p)


def unpack_state(p: bytes) -> State:
    seq, boot, t_us, flags, vbus = _STATE_HEAD.unpack_from(p, 0)
    ms = [MotorState(*_STATE_M.unpack_from(p, _STATE_HEAD.size + i * _STATE_M.size)) for i in range(2)]
    return State(seq, boot, t_us, flags, vbus, ms)


def pack_info(info: Info) -> bytes:
    return frame(T_INFO, _INFO.pack(info.protocol, info.fw_version, info.side.encode()[:1] or b"?",
                                    info.boot_id, info.flags))


def unpack_info(p: bytes) -> Info:
    proto, fw, side, boot, flags = _INFO.unpack_from(p, 0)
    return Info(proto, fw, side.decode(errors="replace"), boot, flags)


class Parser:
    """バイト列を受け取ってフレームを取り出す。CRC が合わないものは捨てて数える。"""

    def __init__(self):
        self.buf = bytearray()
        self.crc_errors = 0
        self.frames = 0

    def feed(self, data: bytes):
        """完成したフレーム [(type, payload), ...] を返す。"""
        self.buf += data
        out = []
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                del self.buf[:-1]  # SYNC の 1 バイト目だけ残す
                return out
            if i:
                del self.buf[:i]
            if len(self.buf) < 4:
                return out
            n = self.buf[3]
            total = 2 + 2 + n + 2
            if len(self.buf) < total:
                return out
            body = bytes(self.buf[2:4 + n])
            (crc,) = struct.unpack_from("<H", self.buf, 4 + n)
            if crc == crc16(body):
                out.append((body[0], body[2:]))
                self.frames += 1
                del self.buf[:total]
            else:
                self.crc_errors += 1
                del self.buf[:2]  # 次の SYNC を探す
