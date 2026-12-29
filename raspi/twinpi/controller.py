"""100 Hz の制御ループと状態の管理。

状態:
  INIT        起動直後。動かさずにジャイロのずれを測り, MKS の返事を待つ
  NEED_CALIB  股関節の原点が無い。脚をいっぱいに縮めて押さえ, キャリブのボタンを長押し (3 秒)
  IDLE        モータは切れている。手で立てて持ち, キャリブのボタンを短く押す (か PC から start) と開始
  RUNNING     方策で倒立。nav (上位の方策) があれば {"cmd": "nav"} で自律走行を始める / やめる
  ESTOP       緊急停止 (MKS の電源が無い)。解除しても IDLE に戻るだけで, 自分では動き出さない
  FAULT       MKS / IMU の異常。直れば IDLE に戻る (動き出すにはボタンか start が要る)

どの状態でも, 緊急停止が押されたら ESTOP。RUNNING から抜ける時は必ずモータを切る。
"""
from __future__ import annotations

import math
import pathlib
import time

import numpy as np

from . import protocol as P
from .attitude import Mahony
from .config import SIDES, hip_zero_from_ref, load_calib, save_calib
from .obs import ObsBuilder, RobotState

STATES = ["INIT", "NEED_CALIB", "IDLE", "RUNNING", "ESTOP", "FAULT"]
LED = {"INIT": "fast", "NEED_CALIB": "double", "IDLE": "slow", "RUNNING": "on", "ESTOP": "fast", "FAULT": "fast"}
BAD_FLAGS = P.F_SENSOR_ERR | P.F_DRIVER_ERR | P.F_OVERCURRENT


class RealClock:
    def now(self):
        return time.monotonic()

    def sleep_until(self, t):
        d = t - time.monotonic()
        if d > 0.0015:
            time.sleep(d - 0.001)
        while time.monotonic() < t:  # 最後の 1 ms は待ち続けて周期をそろえる
            pass


class Controller:
    def __init__(self, cfg, policy, robot, commands, clock, verbose=True, nav=None):
        self.cfg, self.policy, self.robot, self.commands, self.clock = cfg, policy, robot, commands, clock
        self.nav = nav            # twinpi.nav.Navigator (上位の方策)。指令を自分で出す間は人の速度の指令を無視する
        self.meta = policy.meta
        self.dt = float(self.meta["control_dt"])
        self.obs_builder = ObsBuilder(self.meta)
        c = cfg["control"]
        self.c = c
        self.att = Mahony(cfg["imu"]["mahony_kp"], cfg["imu"]["mahony_ki"])
        self.verbose = verbose
        self.hip_lo, self.hip_hi = robot.hip_lo, robot.hip_hi
        self.wheel_tau_max = np.asarray(self.meta["wheel_torque_limit"], dtype=np.float64)
        rng = self.meta["command_ranges"]
        self.cmd_lo = np.array([rng["lin_vel_x"][0], rng["yaw_rate"][0]])
        self.cmd_hi = np.array([rng["lin_vel_x"][1], rng["yaw_rate"][1]])
        self.cmd_rate = np.array([c["vx_accel"], c["yaw_accel"]])
        if self.meta.get("command_accel"):   # 学習で指令をなだらかにした方策は, それより速く変えない
            self.cmd_rate = np.minimum(self.cmd_rate, np.asarray(self.meta["command_accel"], dtype=np.float64))
        # 方策が受ける指令 (balance: vx, wz / drive: vx, wz, height, jump)
        self.cmd_names = self.meta.get("command_names", ["vx", "wz"])
        self.cmd_offset = np.asarray(self.meta.get("command_offset", [0.0] * len(self.cmd_names)))
        self.h_nom = float(self.meta.get("nominal_height", 0.0))
        self.h_range = self.meta.get("height_range") or [self.h_nom, self.h_nom]
        self.h_target = self.h_cmd = self.h_nom
        self.jump_window = self.meta.get("jump_window_s") or 0.0
        self.jump_gap = self.meta.get("jump_min_gap_s") or 0.0
        self.t_jump = -1e9
        self.hip_offset = float(self.meta.get("hip_action_offset", 0.0))
        self._hip_out_since = None

        self.state, self.reason = "INIT", "起動"
        self.t_state = clock.now()
        self.t_prev = None
        self.cmd_target = np.zeros(2)
        self.cmd = np.zeros(2)
        self.t_cmd = -1e9
        self.last_action = np.zeros(4)
        self.hip_target = np.zeros(2)
        self.wheel_cmd = np.zeros(2)
        self.bias = np.zeros(3)
        self._bias_samples = []
        self._imu_fail = 0
        self._ok_since = None
        self.events = []          # [(時刻, 前, 後, 理由)]
        self.log = []             # 1 周期ごとの記録
        self.n_steps = 0
        self.overruns = 0
        self.compute_ms = 0.0
        self.calib = load_calib(cfg)
        if self.calib is not None:
            robot.calib = self.calib
        self.robot.gpio.led.set(LED[self.state])

    # ---------------------------------------------------------------- 状態
    def _go(self, new, reason=""):
        if new == self.state:
            return
        t = self.clock.now()
        self.events.append((round(t, 3), self.state, new, reason))
        if self.verbose:
            print(f"[{t:8.2f}] {self.state} -> {new}  {reason}", flush=True)
        if self.nav is not None and self.nav.active:
            self.nav.stop()
        if new == "RUNNING":
            self.last_action[:] = 0.0
            self.cmd[:] = 0.0
            self.cmd_target[:] = 0.0
            self.h_cmd = self.h_target = self.h_nom
            self.t_jump = -1e9
        self.state, self.reason, self.t_state = new, reason, t
        self.robot.gpio.led.set(LED[new])
        self.commands.reply({"state": new, "msg": reason})

    def _mks_ready(self, s):
        stale = self.cfg["mks"]["stale_ms"] / 1000.0
        if np.any(s.mks_age > stale):
            return False, "MKS の返事が無い / 古い"
        if np.any((s.mks_flags & P.F_CONFIGURED) == 0):
            return False, "MKS の設定待ち"
        if np.any(s.mks_flags & BAD_FLAGS):
            i = int(np.argmax(s.mks_flags & BAD_FLAGS))
            return False, f"MKS-{SIDES[i]} の異常 (flags=0x{int(s.mks_flags[i]):02x})"
        return True, ""

    def _battery_low(self, s, level):
        b = self.cfg["battery"]
        if not b["enabled"] or not math.isfinite(s.vbat):
            return False
        return s.vbat < b["cells"] * b[level]

    def _hip_out_of_range(self, s):
        m = self.c["hip_margin"]
        return bool(np.any(s.hip_q < self.hip_lo - m) or np.any(s.hip_q > self.hip_hi + m))

    def _hip_out_for(self, s, now):
        """可動域の外にいる時間 s。ジャンプで脚を縮め切った時の一瞬の行き過ぎでは止めない (キャリブの誤りなら外れ続ける)。"""
        if not self._hip_out_of_range(s):
            self._hip_out_since = None
            return 0.0
        self._hip_out_since = self._hip_out_since if self._hip_out_since is not None else now
        return now - self._hip_out_since

    def _start_checks(self, s):
        if not self.robot.gpio.motor_power_ok():
            return "緊急停止が押されている"
        ok, why = self._mks_ready(s)
        if not ok:
            return why
        if self.calib is None:
            return "股関節のキャリブがまだ"
        if not s.imu_ok:
            return "IMU が読めない"
        if self.att.tilt() > self.c["start_tilt_max"]:
            return f"傾きすぎ ({math.degrees(self.att.tilt()):.0f} deg)。手で立てて持ってから"
        if self._hip_out_of_range(s):
            return f"股関節の角度が可動域の外 ({np.round(s.hip_q, 2)})。キャリブをやり直す"
        if self._battery_low(s, "stop_v_per_cell"):
            return f"電池が少ない ({s.vbat:.1f} V)"
        return None

    def calibrate(self, s):
        """今の股関節の姿勢を脚をいっぱいに縮めた止まり (= 方策の可動域の上の端, モデルの値) として原点を決める。"""
        ok, why = self._mks_ready(s)
        if not ok:
            return why
        h = self.cfg["mks"]["hip"]
        q_ref = {side: float(self.hip_hi[i]) for i, side in enumerate(SIDES)}
        zero = {side: hip_zero_from_ref(float(s.hip_raw[i]), int(h["sign"][side]), float(h["sensor_gear"]), q_ref[side])
                for i, side in enumerate(SIDES)}
        try:
            self.calib = save_calib(self.cfg, zero, q_ref, note="キャリブのボタン")
        except OSError as e:
            return f"キャリブを保存できない: {e}"
        self.robot.set_calibration(self.calib)
        return None

    # ---------------------------------------------------------------- 1 周期
    def step(self):
        now = self.clock.now()
        self.robot.keep_configured()
        s = self.robot.read()
        dt = self.dt if self.t_prev is None else float(np.clip(now - self.t_prev, 1e-3, 0.05))
        self.t_prev = now

        # 姿勢
        if s.imu_ok:
            self._imu_fail = 0
            if self.state == "INIT":
                self._collect_bias(s)
            self.att.update(s.gyro - self.bias, s.acc, dt)
        else:
            self._imu_fail += 1

        # 入力
        btn = self.robot.gpio.cal.poll(now)
        msgs = self.commands.poll()
        want_start = btn == "short" and self.state != "RUNNING"
        want_stop = btn == "short" and self.state == "RUNNING"
        want_calib = btn == "long"
        nav_on = self.nav is not None and self.nav.active
        for m in msgs:
            if nav_on and ("vx" in m or "wz" in m or "h" in m or "jump" in m):
                continue
            if "vx" in m or "wz" in m:
                self.cmd_target = np.clip([float(m.get("vx", 0.0)), float(m.get("wz", 0.0))], self.cmd_lo, self.cmd_hi)
                self.t_cmd = now
            if "h" in m:
                self.h_target = float(np.clip(float(m["h"]), *self.h_range))
            if m.get("jump") and self.state == "RUNNING" and "jump" in self.cmd_names:
                if now - self.t_jump > self.jump_window + self.jump_gap:
                    self.t_jump = now
            c = m.get("cmd")
            want_start |= c == "start"
            want_stop |= c == "stop"
            want_calib |= c == "calib"
            # 1 つのボタンで開始と停止 (DualSense の OPTIONS, キャリブのボタンの短押しと同じ)
            want_start |= c == "toggle" and self.state != "RUNNING"
            want_stop |= c == "toggle" and self.state == "RUNNING"
            if c == "status":
                self.commands.reply(self.status(s))
            if c == "nav" and self.nav is not None and self.state == "RUNNING":
                self._toggle_nav(now)

        power_ok = self.robot.gpio.motor_power_ok()
        st = self.state
        if st != "INIT" and not power_ok:
            self._go("ESTOP", "緊急停止 (MKS の電源が無い)")
        elif st == "INIT":
            if self._bias_done():
                if not power_ok:
                    self._go("ESTOP", "緊急停止 (MKS の電源が無い)")
                else:
                    ok, why = self._mks_ready(s)
                    if ok:
                        self._go("IDLE" if self.calib else "NEED_CALIB", "準備できた")
                    elif now - self.t_state > 10.0:
                        self._go("FAULT", why)
        elif st == "ESTOP":
            ok, _ = self._mks_ready(s)
            if ok:  # 電源が戻り, MKS も設定し直した。自分では動き出さない
                self._go("IDLE" if self.calib else "NEED_CALIB", "緊急停止を解除した (開始はボタンか start)")
        elif st == "FAULT":
            ok, why = self._mks_ready(s)
            ok = ok and self._imu_fail == 0
            if ok:
                self._ok_since = self._ok_since or now
                if now - self._ok_since > 0.5:
                    self._go("IDLE" if self.calib else "NEED_CALIB", "異常が直った")
            else:
                self._ok_since = None
        elif st in ("NEED_CALIB", "IDLE"):
            if want_calib:
                err = self.calibrate(s)
                if err:
                    self.commands.reply({"state": st, "msg": "キャリブできない: " + err})
                    if self.verbose:
                        print("[calib] できない:", err)
                else:
                    if self.verbose:
                        print(f"[calib] 股関節の原点を保存した: {self.calib['hip_zero']}")
                    self._go("IDLE", "キャリブした")
            elif want_start and st == "IDLE":
                why = self._start_checks(s)
                if why:
                    self.commands.reply({"state": st, "msg": "開始できない: " + why})
                    if self.verbose:
                        print("[start] できない:", why)
                else:
                    self._go("RUNNING", "開始")
            elif want_start:
                self.commands.reply({"state": st, "msg": "先にキャリブ (脚を縮めてボタンを長押し)"})
        elif st == "RUNNING":
            ok, why = self._mks_ready(s)
            if not ok:
                self._go("FAULT", why)
            elif np.any(s.mks_flags & P.F_WATCHDOG):
                self._go("FAULT", "MKS のウォッチドッグが働いた (指令が途切れた)")
            elif self._imu_fail > 3:
                self._go("FAULT", "IMU が読めない")
            elif self.att.tilt() > self.c["fall_tilt"]:
                self._go("IDLE", f"転倒 ({math.degrees(self.att.tilt()):.0f} deg)")
            elif self._hip_out_for(s, now) > self.c["hip_out_s"]:
                self._go("FAULT", f"股関節の角度が可動域の外 {np.round(s.hip_q, 2)}")
            elif self._battery_low(s, "stop_v_per_cell"):
                self._go("IDLE", f"電池が少ない ({s.vbat:.1f} V)")
            elif want_stop:
                self._go("IDLE", "停止")

        # 出力
        if self.state == "RUNNING":
            if self.nav is not None and self.nav.active:
                self._nav_command(now, dt, s)
            else:
                self._update_command(now, dt)
            rs = RobotState(ang_vel=s.gyro - self.bias, gravity=self.att.gravity(), hip_pos=s.hip_q,
                            hip_vel=s.hip_dq, wheel_vel=s.wheel_dq)
            obs = self.obs_builder(rs, self.command_vector(now) - self.cmd_offset, self.last_action)
            a = np.clip(self.policy(obs), -1.0, 1.0)
            self.hip_target = np.clip(self.hip_offset + a[:2] * self.meta["hip_action_scale"], self.hip_lo,
                                      self.hip_hi)
            self.wheel_cmd = a[2:] * self.wheel_tau_max
            self.robot.write(True, self.hip_target, self.wheel_cmd)
            self.last_action = a
        else:
            self.wheel_cmd[:] = 0.0
            self.robot.write(False)
        self._record(s)
        self.n_steps += 1
        return s

    def _update_command(self, now, dt):
        if now - self.t_cmd > self.c["command_timeout_s"]:
            self.cmd_target[:] = 0.0
            self.h_target = self.h_nom
        step = self.cmd_rate * dt
        self.cmd += np.clip(self.cmd_target - self.cmd, -step, step)
        hs = self.c["height_rate"] * dt
        self.h_cmd += float(np.clip(self.h_target - self.h_cmd, -hs, hs))

    def _toggle_nav(self, now):
        if self.nav.active:
            self.nav.stop()
            self.cmd_target[:] = 0.0
            self.h_target = self.h_cmd
            msg = "自律走行をやめた"
        else:
            self.nav.start(now)
            msg = "自律走行を始めた"
        if self.verbose:
            print(f"[{now:8.2f}] {msg}", flush=True)
        self.commands.reply({"state": self.state, "msg": msg})

    def _nav_command(self, now, dt, s):
        """上位の方策の指令をそのまま使う (学習でも下位の指令を直接書いていて, 変化の上限は無い)。"""
        out = self.nav.update(now, dt, s.hip_q, s.hip_dq, s.wheel_dq, s.gyro - self.bias, self.att.gravity(),
                              self.jump_phase(now))
        self.t_cmd = now
        if out is None:
            return
        if out.finished:
            self.cmd[:] = 0.0
            self.cmd_target[:] = 0.0
            self.h_target = self.h_cmd
            if self.verbose:
                print(f"[{now:8.2f}] 自律走行: 全部の関門を越えた", flush=True)
            self.commands.reply({"state": self.state, "msg": "自律走行: 全部の関門を越えた"})
            return
        self.cmd[:] = [out.vx, out.wz]
        self.cmd_target[:] = self.cmd
        self.h_cmd = self.h_target = float(np.clip(out.h, *self.h_range))
        if out.jump and "jump" in self.cmd_names and now - self.t_jump > self.jump_window + self.jump_gap:
            self.t_jump = now

    def jump_phase(self, now):
        """合図から jump_window の間 1 → 0 (学習の観測と同じ)。"""
        e = now - self.t_jump
        return 1.0 - e / self.jump_window if 0.0 <= e < self.jump_window else 0.0

    def command_vector(self, now):
        v = {"vx": self.cmd[0], "wz": self.cmd[1], "height": self.h_cmd, "jump": self.jump_phase(now)}
        return np.array([v[k] for k in self.cmd_names])

    def _collect_bias(self, s):
        # 加速度の大きさは振動で 1 サンプルずつは揺れるので, 区間の平均で見る
        self._bias_samples.append(np.concatenate([s.gyro, [np.linalg.norm(s.acc)]]))
        n = int(self.cfg["imu"]["bias_seconds"] / self.dt)
        if len(self._bias_samples) >= n:
            g = np.array(self._bias_samples[-n:])
            an = g[:, 3].mean()
            g = g[:, :3]
            if np.all(g.std(0) < 0.02) and 0.9 * 9.81 < an < 1.1 * 9.81:   # 動かしていない
                self.bias = g.mean(0)
                self.att.reset_from_acc(s.acc)
                self._bias_ok = True
            else:
                self._bias_samples = self._bias_samples[-n // 2:]

    def _bias_done(self):
        return getattr(self, "_bias_ok", False)

    # ---------------------------------------------------------------- 記録
    def _record(self, s):
        self.log.append(np.concatenate([
            [s.t, STATES.index(self.state), self.att.tilt()], self.att.gravity(), s.gyro - self.bias, s.acc,
            s.hip_q, s.hip_dq, s.wheel_dq, self.cmd, [self.h_cmd, self.jump_phase(s.t)], self.last_action,
            self.hip_target, self.wheel_cmd,
            s.hip_tau, s.wheel_tau, np.minimum(s.mks_age, 9.9), [s.vbat, s.ibat, self.compute_ms]]))

    LOG_COLUMNS = (["t", "state", "tilt", "grav_x", "grav_y", "grav_z", "gyro_x", "gyro_y", "gyro_z",
                    "acc_x", "acc_y", "acc_z", "hip_q_R", "hip_q_L", "hip_dq_R", "hip_dq_L",
                    "wheel_dq_R", "wheel_dq_L", "cmd_vx", "cmd_wz", "cmd_h", "jump_phase", "a_hip_R", "a_hip_L", "a_wheel_R",
                    "a_wheel_L", "hip_tgt_R", "hip_tgt_L", "wheel_tau_R", "wheel_tau_L",
                    "hip_tau_meas_R", "hip_tau_meas_L", "wheel_tau_meas_R", "wheel_tau_meas_L",
                    "mks_age_R", "mks_age_L", "vbat", "ibat", "compute_ms"])

    def save_log(self, path):
        if not self.log:
            return None
        path = pathlib.Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        import json
        np.savez_compressed(path, data=np.array(self.log, dtype=np.float32), columns=np.array(self.LOG_COLUMNS),
                            states=np.array(STATES), events=np.array(json.dumps(self.events, ensure_ascii=False)),
                            policy=np.array(str(self.policy.path)),
                            **({"nav": np.array(self.nav.log, dtype=np.float32)} if self.nav is not None and self.nav.log else {}))
        return path

    def status(self, s=None):
        return {"state": self.state, "msg": self.reason, "tilt_deg": round(math.degrees(self.att.tilt()), 1),
                "cmd": [round(float(x), 2) for x in self.cmd], "h": round(self.h_cmd, 3),
                "calibrated": self.calib is not None, "commands": self.cmd_names,
                "nav": None if self.nav is None else {"active": self.nav.active, "gate": self.nav.tracker.target},
                "vbat": None if s is None or not math.isfinite(s.vbat) else round(s.vbat, 2),
                "overruns": self.overruns}


def run_loop(ctrl: Controller, clock, until=None, should_stop=lambda: False, overrun_warn_ms=3.0):
    """ctrl.dt ごとに ctrl.step() を呼ぶ。until (時刻) か should_stop() で終わる。"""
    t_next = clock.now()
    while not should_stop() and (until is None or clock.now() < until):
        t0 = time.perf_counter()
        ctrl.step()
        ctrl.compute_ms = (time.perf_counter() - t0) * 1e3
        if ctrl.compute_ms > overrun_warn_ms:
            ctrl.overruns += 1
        t_next += ctrl.dt
        if clock.now() > t_next + ctrl.dt:  # 大きく遅れたら追いつこうとせずに合わせ直す
            t_next = clock.now()
        clock.sleep_until(t_next)
