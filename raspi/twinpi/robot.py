"""ロボットの入出力をまとめる: MKS x2 (股関節と車輪), IMU, 電池, GPIO。

実機でもシミュレーション (sim.py) でも同じクラスを使う。違うのは渡す部品 (links, imu, battery, gpio, clock) だけ。
関節の値はすべて学習のモデルと同じ向きと原点 (変換は MKS のファームがする)。並びは [R, L]。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import math

import numpy as np

from . import protocol as P
from .config import SIDES, hip_window_lo, imu_rotation


@dataclass
class Sensors:
    t: float = 0.0
    gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))   # 胴体座標 rad/s (バイアスはまだ引いていない)
    acc: np.ndarray = field(default_factory=lambda: np.zeros(3))    # 胴体座標 m/s²
    imu_ok: bool = True
    hip_q: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hip_dq: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hip_raw: np.ndarray = field(default_factory=lambda: np.zeros(2))
    wheel_dq: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hip_tau: np.ndarray = field(default_factory=lambda: np.zeros(2))
    wheel_tau: np.ndarray = field(default_factory=lambda: np.zeros(2))
    mks_flags: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.int64))
    mks_age: np.ndarray = field(default_factory=lambda: np.full(2, np.inf))
    mks_boot: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.int64))
    vbat: float = float("nan")
    ibat: float = float("nan")


class Robot:
    def __init__(self, cfg, meta, links, imu, battery, gpio, clock):
        self.cfg, self.meta = cfg, meta
        self.links = links            # {'R': MksLink, 'L': MksLink}
        self.imu, self.battery, self.gpio, self.clock = imu, battery, gpio, clock
        self.R_imu = imu_rotation(cfg)
        self.hip_lo = np.array([r[0] for r in meta["hip_range"]])
        self.hip_hi = np.array([r[1] for r in meta["hip_range"]])
        self.calib = None
        self._cfg_sent_boot = {s: None for s in SIDES}
        self._t_cfg = {s: -1e9 for s in SIDES}
        self._bat_t, self._bat = -1e9, (float("nan"), float("nan"))

    # ---------------------------------------------------------------- 設定
    def motor_configs(self, side):
        m, meta = self.cfg["mks"], self.meta
        h, w = m["hip"], m["wheel"]
        i = SIDES.index(side)
        hip_range = (float(self.hip_lo[i]), float(self.hip_hi[i]))
        calibrated = self.calib is not None
        hip = P.MotorConfig(
            mode=P.MODE_PD if calibrated else P.MODE_OFF,
            sign=int(h["sign"][side]), gear=float(h["gear"]), kt=float(h["kt"]), i_max=float(h["i_max"]),
            tau_max=float(meta["hip_torque_limit"][i]),
            zero=float(self.calib["hip_zero"][side]) if calibrated else 0.0,
            win_lo=hip_window_lo(hip_range, float(h["sensor_gear"])), vel_tf=float(h["vel_tf"]),
            sensor_gear=float(h["sensor_gear"]))
        wheel = P.MotorConfig(
            mode=P.MODE_TORQUE, sign=int(w["sign"][side]), gear=float(w["gear"]), kt=float(w["kt"]),
            i_max=float(w["i_max"]), tau_max=float(meta["wheel_torque_limit"][i]), zero=0.0, win_lo=-np.pi,
            vel_tf=float(w["vel_tf"]), sensor_gear=float(w["sensor_gear"]))
        return [hip, wheel]

    def set_calibration(self, calib):
        """キャリブの値を変えたら MKS に送り直す。"""
        self.calib = calib
        for s in SIDES:
            self._send_config(s)

    def _send_config(self, side):
        m = self.cfg["mks"]
        self.links[side].configure(self.motor_configs(side), m["stream_hz"], m["watchdog_ms"])
        self._t_cfg[side] = self.clock.now()

    def keep_configured(self):
        """MKS が再起動した (boot_id が変わった, CONFIG を持っていない) ら設定を送り直す。送り直した side を返す。"""
        sent = []
        for s in SIDES:
            st, age = self.links[s].latest()
            if st is None:
                continue
            need = not (st.flags & P.F_CONFIGURED) or st.boot_id != self._cfg_sent_boot[s]
            if need and self.clock.now() - self._t_cfg[s] > 0.2:
                self._send_config(s)
                self._cfg_sent_boot[s] = st.boot_id
                sent.append(s)
        return sent

    # ---------------------------------------------------------------- 読む
    def read(self) -> Sensors:
        out = Sensors(t=self.clock.now())
        try:
            g, a = self.imu.read()
            out.gyro, out.acc = self.R_imu @ g, self.R_imu @ a
        except Exception:  # noqa: BLE001  I2C の一時的な失敗
            out.imu_ok = False
        vbus = [float("nan")] * len(SIDES)
        for i, s in enumerate(SIDES):
            st, age = self.links[s].latest()
            out.mks_age[i] = age
            if st is None:
                continue
            out.hip_q[i], out.hip_dq[i], out.hip_raw[i] = st.motors[0].q, st.motors[0].dq, st.motors[0].raw
            out.wheel_dq[i] = st.motors[1].dq
            out.hip_tau[i], out.wheel_tau[i] = st.motors[0].tau, st.motors[1].tau
            out.mks_flags[i], out.mks_boot[i] = st.flags, st.boot_id
            vbus[i] = st.vbus
        if self.battery is not None and out.t - self._bat_t > 0.1:  # 10 Hz で十分
            try:
                self._bat = self.battery.read()
            except Exception:  # noqa: BLE001
                self._bat = (float("nan"), float("nan"))
            self._bat_t = out.t
        out.vbat, out.ibat = self._bat
        if self.battery is None and self.cfg["battery"].get("source", "ina226") == "mks":
            v = [x for x in vbus if math.isfinite(x)]   # INA226 が無い時は MKS V2.0 の電源電圧 (低い方)
            out.vbat, out.ibat = (min(v) if v else float("nan")), float("nan")
        return out

    # ---------------------------------------------------------------- 書く
    def write(self, enable: bool, hip_target=(0.0, 0.0), wheel_tau=(0.0, 0.0)):
        kp, kd = float(self.meta["hip_kp"]), float(self.meta["hip_kd"])
        en = 0b11 if enable else 0
        for i, s in enumerate(SIDES):
            cmds = [P.MotorCommand(float(hip_target[i]), kp, kd, 0.0),
                    P.MotorCommand(float(wheel_tau[i]), 0.0, 0.0, 0.0)]
            self.links[s].command(en, cmds)

    def close(self):
        for s in SIDES:
            try:
                self.write(False)
            except Exception:  # noqa: BLE001
                pass
        for obj in list(self.links.values()) + [self.imu, self.battery, self.gpio]:
            try:
                obj.close()
            except Exception:  # noqa: BLE001
                pass
