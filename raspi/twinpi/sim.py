"""実機の代わりに MuJoCo で動かす (Mac での確認用。Pi では使わない)。

Pi のコード (controller, robot, mks, protocol) は実機と同じものを使い, 外側だけを差し替える:
  FakeMks   : MKS のファームと同じ動き (CONFIG / COMMAND を受け, PD を 1 kHz で回し, STATE を送る)。
              エンコーダの取り付けのずれ (原点) は乱数で決め, Pi はキャリブで求める
  SimImu    : MuJoCo の加速度とジャイロ + ノイズ + ずれ。取り付けの回転 (R_body_imu) も逆に掛ける
  SimClock  : sleep_until() でシミュレーションを進める
  手        : 開始前に胴体を立てて持つ, キャリブの時に脚を縮める, 押す (外乱)
学習 (Genesis) とは別の物理エンジンで動くので, sim-to-sim の確認にもなる。
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import protocol as P
from .config import ROOT, SIDES, imu_rotation


class World:
    PD_DT = 0.001  # MKS の PD の周期

    def __init__(self, cfg, model_path=None, seed=0, knee_spring=True, course=None, face_camera=False):
        self.cfg = cfg
        path = str(model_path or ROOT / "hardware/model/twin.xml")
        self.course = None
        if course is not None:   # 自律走行のコース (twinpi/sim_course.py) と顔のカメラを足す
            from .sim_course import add_course
            spec = mujoco.MjSpec.from_file(path)
            self.course = add_course(spec, course)
            self.m = spec.compile()
        elif face_camera:        # コース無しで顔のカメラだけ (run.py --sim --pad)
            from .sim_course import add_face_camera
            spec = mujoco.MjSpec.from_file(path)
            add_face_camera(spec)
            self.m = spec.compile()
        else:
            self.m = mujoco.MjModel.from_xml_path(path)
        self._widen_floor()
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.h = self.m.opt.timestep
        self.base = self.m.body("base").id
        self.jq = {n: self.m.jnt_qposadr[self.m.joint(n).id] for n in
                   ["hip_R", "hip_L", "wheel_R", "wheel_L"]}
        self.jv = {n: self.m.jnt_dofadr[self.m.joint(n).id] for n in self.jq}
        self.act = {n: self.m.actuator(n).id for n in self.jq}
        self.sens = {n: (self.m.sensor_adr[self.m.sensor(n).id], self.m.sensor_dim[self.m.sensor(n).id])
                     for n in ("imu_gyro", "imu_acc")}
        self.power_ok = True           # 緊急停止 (False でモータの電源を切る)
        self.hold = True               # 手で胴体を立てて持っている
        self.hold_pose = None
        self.hip_push = 0.0            # 手で股関節を押す (キャリブ用, N·m)
        self.push_force = np.zeros(3)  # 胴体を押す力 (N, 世界座標)
        self.push_until = -1.0
        self.mks = {}
        self.floor = self.m.geom("floor").id
        self.wheel_bodies = {self.m.body("wheel_R").id, self.m.body("wheel_L").id}
        # 膝のばね (twin.xml の <custom> の knee_spring = R, k, Fi, qe, slack)。紐は立ち姿勢で張り, 伸ばす側でたるむ
        # 片側だけの力なので MuJoCo の関節のばねにはできない。学習 (learning/twr/robot.py) と同じ計算
        try:
            self.knee_spring = np.array(self.m.numeric("knee_spring").data, dtype=float)
        except KeyError:
            self.knee_spring = None
        if not knee_spring:
            self.knee_spring = None   # 膝のばねを外した機体 (policy meta の knee_spring)
        self.knee_q = [self.m.jnt_qposadr[self.m.joint(f"knee_passive_{s}").id] for s in "RL"]
        self.knee_v = [self.m.jnt_dofadr[self.m.joint(f"knee_passive_{s}").id] for s in "RL"]
        self.reset()

    def _widen_floor(self, half=30.0):
        """床を描く範囲を広げる (twin.xml は 6 m 四方。当たりは平面なのでもとから無限)。マスの大きさは変えない。
        照明は真上からの平行光にして, 遠くまで同じ明るさにする。"""
        m = self.m
        fl = m.geom("floor").id
        old = float(m.geom_size[fl, 0])
        if m.geom_matid[fl] >= 0:
            m.mat_texrepeat[m.geom_matid[fl]] *= half / old
        m.geom_size[fl, :2] = half
        if m.nlight:
            m.light_type[:] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        m.vis.map.zfar = max(m.vis.map.zfar, 2 * half / m.stat.extent)

    def reset(self, tilt=0.0):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[2] = self.m.body_pos[self.base][2] + 0.002
        if tilt:
            self.d.qpos[3:7] = [math.cos(tilt / 2), 0, math.sin(tilt / 2), 0]
        mujoco.mj_forward(self.m, self.d)
        self.hold_pose = (self.d.qpos[:3].copy(), np.array([1.0, 0, 0, 0]))

    def add_mks(self, side, fake):
        self.mks[side] = fake

    def joint(self, name):
        return float(self.d.qpos[self.jq[name]]), float(self.d.qvel[self.jv[name]])

    # ---------------------------------------------------------------- 進める
    def advance_to(self, t_end):
        while self.t < t_end - 1e-9:
            self._substep()

    def _substep(self):
        k = int(round(self.t / self.h))
        if k % int(round(self.PD_DT / self.h)) == 0:
            for f in self.mks.values():
                f.tick(self.t)
        self.d.xfrc_applied[:] = 0.0
        self.d.qfrc_applied[:] = 0.0
        if self.hold:
            self._apply_hold()
        if self.hip_push:
            for n in ("hip_R", "hip_L"):
                self.d.qfrc_applied[self.jv[n]] += self.hip_push
        if self.knee_spring is not None:
            r, k, fi, qe, slack = self.knee_spring
            for qa, va in zip(self.knee_q, self.knee_v):
                s = r * (qe - self.d.qpos[qa]) - slack
                if s > 0:  # 初張力は紐の伸び 0.5 mm の間に入れる (learning/twr/robot.py の knee_spring_torque と同じ)
                    self.d.qfrc_applied[va] += r * (fi * min(s / 0.0005, 1.0) + k * s)
        if self.t < self.push_until:
            self.d.xfrc_applied[self.base, :3] = self.push_force
        mujoco.mj_step(self.m, self.d)
        self.t += self.h

    def _apply_hold(self):
        """胴体を手で持つ: 位置の高さと向き (立てた姿勢) にばねで引き寄せる。前後左右と高さは少し自由。"""
        p, q = self.hold_pose
        x, v = self.d.qpos[:3], self.d.qvel[:3]
        f = np.array([-500 * (x[0] - p[0]) - 30 * v[0], -500 * (x[1] - p[1]) - 30 * v[1],
                      -3000 * (x[2] - p[2]) - 60 * v[2]])
        err = np.zeros(3)
        mujoco.mju_subQuat(err, q, self.d.qpos[3:7].copy())  # 今の向き → 目標の向き (胴体座標)
        w = self.d.qvel[3:6]  # 胴体座標の角速度
        R = self.d.xmat[self.base].reshape(3, 3)
        tau = R @ (30.0 * err - 1.5 * w)
        self.d.xfrc_applied[self.base, :3] += f
        self.d.xfrc_applied[self.base, 3:] += tau

    def motor_currents(self):
        """各モータの電流の見込み (A, モータ側の q 軸電流 = トルクを作る電流)。{"hip_R": .., "wheel_R": .., ...}
        MKS が出している関節トルク / (減速比 x トルク定数)。MKS が設定を受け取る前は 0。"""
        out = {}
        for s, f in self.mks.items():
            for i, j in enumerate(("hip", "wheel")):
                c = f.cfg[i] if f.cfg else None
                out[f"{j}_{s}"] = 0.0 if c is None else f.tau[i] / (c.gear * c.kt)
        return out

    def push(self, force_xyz, duration=0.1):
        self.push_force = np.asarray(force_xyz, dtype=np.float64)
        self.push_until = self.t + duration

    def wheels_in_air(self):
        """両輪とも床に触れていない。"""
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g = {int(c.geom1), int(c.geom2)}
            if self.floor in g and any(self.m.geom_bodyid[x] in self.wheel_bodies for x in g):
                return False
        return True

    def hurdle_contact(self):
        """ハードル (柱かバー) に何かが触れている。"""
        if self.course is None:
            return False
        ids = getattr(self, "_hurdle_ids", None)
        if ids is None:
            ids = self._hurdle_ids = {self.m.geom(n).id for n in self.course.hurdle_geoms}
        return any(int(self.d.contact[i].geom1) in ids or int(self.d.contact[i].geom2) in ids for i in range(self.d.ncon))

    def base_pos(self):
        return self.d.xpos[self.base].copy()

    def base_height(self):
        return float(self.d.xpos[self.base][2])

    def tilt(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        return float(np.arccos(np.clip(R[2, 2], -1, 1)))

    def base_vel_body(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        return R.T @ self.d.qvel[:3], self.d.qvel[3:6].copy()


class SimClock:
    def __init__(self, world):
        self.world = world

    def now(self):
        return self.world.t

    def sleep_until(self, t):
        self.world.advance_to(t)


class SimImu:
    def __init__(self, world, cfg, gyro_bias=(0.01, -0.02, 0.005), gyro_noise=0.005, acc_noise=0.05):
        self.w = world
        self.R = imu_rotation(cfg)  # 胴体 = R @ センサ → センサ = R.T @ 胴体
        self.bias = np.asarray(gyro_bias, dtype=np.float64)
        self.gn, self.an = gyro_noise, acc_noise

    def read(self):
        a0, _ = self.w.sens["imu_gyro"]
        b0, _ = self.w.sens["imu_acc"]
        g = self.w.d.sensordata[a0:a0 + 3].copy()
        a = self.w.d.sensordata[b0:b0 + 3].copy()
        rng = self.w.rng
        g = g + self.bias + rng.normal(0, self.gn, 3)
        a = a + rng.normal(0, self.an, 3)
        return self.R.T @ g, self.R.T @ a

    def close(self):
        pass


class SimBattery:
    def __init__(self, v=15.8):
        self.v = v

    def read(self):
        return self.v, 1.5

    def close(self):
        pass


class SimTransport:
    """MksLink と FakeMks をつなぐ (バイト列をそのまま渡す)。"""

    def __init__(self, fake):
        self.fake = fake
        self.link = None

    def attach(self, link):
        self.link = link
        self.fake.out = link.feed

    def write(self, data):
        self.fake.receive(data)

    def poll(self, dt):
        self.fake.world.advance_to(self.fake.world.t + dt)

    def close(self):
        pass


class FakeMks:
    """MKS のファーム (firmware/mks_esp32_foc/src/main.cpp) と同じ計算をする。"""
    FW_VERSION = 7

    def __init__(self, world, side, sign=(1, -1), sensor_gear=(1.0, 1.0), seed=0):
        self.world, self.side = world, side
        rng = np.random.default_rng(seed + (0 if side == "R" else 1))
        self.joints = (f"hip_{side}", f"wheel_{side}")
        # 実機の配線で決まるもの (Pi は知らない): モータの向き, センサの回転 / 関節の回転, センサの原点
        self.true_sign = sign
        self.true_sensor_gear = sensor_gear
        self.true_zero = rng.uniform(0, 2 * math.pi, 2)
        self.out = lambda b: None
        self.parser = P.Parser()
        self._boot(rng)

    def _boot(self, rng=None):
        rng = rng or self.world.rng
        self.boot_id = int(rng.integers(1, 2 ** 31))
        self.cfg = None
        self.stream_hz, self.wd_ms = 250, 50
        self.enable = 0
        self.cmds = [P.MotorCommand(), P.MotorCommand()]
        self.seq = 0
        self.t_cmd = -1e9
        self.t_stream = -1e9
        self.flags = 0
        self.q0 = [0.0, 0.0]
        self.theta0 = [0.0, 0.0]
        self.dq_f = [0.0, 0.0]
        self.tau = [0.0, 0.0]
        self.powered = True

    # ---------------------------------------------------------------- モータの値
    def _theta(self, i):
        """センサの連続した角度 (rad)。生の値は 2π で割った余り。"""
        q, _ = self.world.joint(self.joints[i])
        return self.true_zero[i] + self.true_sign[i] * self.true_sensor_gear[i] * q

    def _theta_vel(self, i):
        _, dq = self.world.joint(self.joints[i])
        return self.true_sign[i] * self.true_sensor_gear[i] * dq

    # ---------------------------------------------------------------- 受信
    def receive(self, data):
        if not self.powered:
            return
        for t, p in self.parser.feed(data):
            if t == P.T_HELLO:
                self.out(P.pack_info(P.Info(P.PROTOCOL_VERSION, self.FW_VERSION, self.side, self.boot_id,
                                            self.flags)))
            elif t == P.T_CONFIG:
                ms, hz, wd = P.unpack_config(p)
                self.cfg, self.stream_hz, self.wd_ms = ms, hz, wd
                for i, m in enumerate(ms):  # 起動した時の関節角: 窓の中の値を選び, あとは連続して追う
                    raw = self._theta(i) % (2 * math.pi)
                    width = 2 * math.pi / m.sensor_gear
                    qa = m.sign * (raw - m.zero) / m.sensor_gear
                    self.q0[i] = m.win_lo + ((qa - m.win_lo) % width)
                    self.theta0[i] = self._theta(i)
                self.flags |= P.F_CONFIGURED
            elif t == P.T_COMMAND:
                self.seq, self.enable, self.cmds = P.unpack_command(p)
                self.t_cmd = self.world.t
                self.flags &= ~P.F_WATCHDOG
            elif t == P.T_SET_SIDE:
                self.side = p[:1].decode()

    # ---------------------------------------------------------------- 1 kHz
    def tick(self, t):
        w = self.world
        if not w.power_ok:
            if self.powered:   # 電源が切れた: ファームは止まる
                self.powered = False
                for j in self.joints:
                    w.d.ctrl[w.act[j]] = 0.0
            return
        if not self.powered:   # 電源が戻った: 起動し直す (設定は消える)
            self._boot()
            return
        if self.cfg is not None and (t - self.t_cmd) * 1000 > self.wd_ms and self.enable:
            self.enable = 0
            self.flags |= P.F_WATCHDOG
        en = self.enable if self.cfg is not None else 0
        q, dq = [0.0, 0.0], [0.0, 0.0]
        for i in range(2):
            j = self.joints[i]
            if self.cfg is None:
                w.d.ctrl[w.act[j]] = 0.0
                continue
            m = self.cfg[i]
            q[i] = self.q0[i] + m.sign * (self._theta(i) - self.theta0[i]) / m.sensor_gear
            raw_dq = m.sign * self._theta_vel(i) / m.sensor_gear
            a = World.PD_DT / (m.vel_tf + World.PD_DT)
            self.dq_f[i] += a * (raw_dq - self.dq_f[i])
            dq[i] = self.dq_f[i]
            c = self.cmds[i]
            tau = 0.0
            if en & (1 << i):
                if m.mode == P.MODE_PD:
                    tau = c.kp * (c.target - q[i]) - c.kd * dq[i] + c.tau_ff
                elif m.mode == P.MODE_TORQUE:
                    tau = c.target + c.tau_ff
                tau = float(np.clip(tau, -m.tau_max, m.tau_max))
                i_lim = m.i_max * m.kt * m.gear
                tau = float(np.clip(tau, -i_lim, i_lim))
            self.tau[i] = tau
            # 実機ではモータの向きに直して電流にする。シミュレーションの関節は学習のモデルと同じ向きなので,
            # 符号 m.sign が実機の true_sign と合っていなければ逆向きに効く (それも再現する)
            w.d.ctrl[w.act[j]] = tau * m.sign * self.true_sign[i]
        if en:
            self.flags |= P.F_ENABLED
        else:
            self.flags &= ~P.F_ENABLED
        if t - self.t_stream >= 1.0 / max(self.stream_hz, 1) - 1e-9:
            self.t_stream = t
            ms = []
            for i in range(2):
                raw = self._theta(i) % (2 * math.pi)
                kt = self.cfg[i].kt if self.cfg else 1.0
                g = self.cfg[i].gear if self.cfg else 1.0
                ms.append(P.MotorState(q[i], dq[i], raw, self.tau[i] / (kt * g), self.tau[i]))
            st = P.State(self.seq, self.boot_id, int(t * 1e6), self.flags, 15.8, ms)
            self.out(P.pack_state(st))


class MockLed:
    def __init__(self):
        self.pattern = "off"

    def set(self, p):
        self.pattern = p

    def close(self):
        pass


def sim_config(cfg):
    """シミュレーション用の設定: 股関節の電流の上限は mks.hip.sim_i_max (あれば)。実機の i_max (MKS V2.0 で 3 A) では跳べないので,
    発表のデモなどシミュレーションは前の版 (12 A) で動かす。cfg は書き換えずに写しを返す。"""
    hip = cfg["mks"]["hip"]
    if "sim_i_max" not in hip:
        return cfg
    return dict(cfg, mks=dict(cfg["mks"], hip=dict(hip, i_max=float(hip["sim_i_max"]))))


def make_sim_robot(cfg, meta, seed=0, true_sign=None, course=None, face_camera=False):
    """(robot, world, clock) を作る。true_sign: {'R': (hip, wheel), 'L': ...} 実機のモータの向き (既定は config と同じ)。"""
    cfg = sim_config(cfg)
    from .gpio_io import MockGpio
    from .mks import MksLink
    from .robot import Robot

    world = World(cfg, seed=seed, knee_spring=meta.get("knee_spring", True), course=course, face_camera=face_camera)
    clock = SimClock(world)
    links = {}
    for s in SIDES:
        sg = true_sign[s] if true_sign else (cfg["mks"]["hip"]["sign"][s], cfg["mks"]["wheel"]["sign"][s])
        fake = FakeMks(world, s, sign=sg, sensor_gear=(cfg["mks"]["hip"]["sensor_gear"], cfg["mks"]["wheel"]["sensor_gear"]),
                       seed=seed)
        world.add_mks(s, fake)
        tr = SimTransport(fake)
        link = MksLink(tr, name=f"FakeMKS-{s}", clock=clock.now)
        tr.attach(link)
        links[s] = link
    gpio = MockGpio()
    gpio.led = MockLed()

    class _Gpio:  # 緊急停止は world の電源とつなぐ
        def __init__(self):
            self.cal = gpio.cal
            self.led = gpio.led
            self.mock = gpio

        def motor_power_ok(self):
            return world.power_ok

        def close(self):
            pass

    robot = Robot(cfg, meta, links, SimImu(world, cfg), SimBattery(), _Gpio(), clock)
    return robot, world, clock
