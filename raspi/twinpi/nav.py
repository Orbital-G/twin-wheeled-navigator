"""上位の方策 (learning の task hurdle) を Pi で動かす: AprilTag とオドメトリで目標の関門の位置を推定し,
10 Hz で下位の方策 (slope) への指令 [vx, wz, 車高, ジャンプ] を出す。

学習 (learning/twr/nav.py) と同じ考え方:
  関門は順に [ハードル, ハードル, 坂, ジャンプ] (config.yaml の nav.course)。1 つずつ目標にし, 越えたら次へ
  タグが見えたら, タグの位置と向きから関門 (レーンの真ん中) の位置とレーンの向きを測り直す
  見えない間は, 最後に測った位置をオドメトリ (車輪とジャイロ) で動かして使う
  観測の並びとスケールは policy.npz (上位) の meta と learning/tools/export_policy.py の NAV_OBS_LAYOUT
座標: 「向きの座標」= ロボットの向き (yaw) だけを持つ水平な座標 (x 前, y 左, z 上)。学習の target_in_robot と同じ
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass

import numpy as np

KIND_INDEX = {"hurdle": 0, "slope": 1, "jump": 2}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def level_rotation(gravity):
    """胴体座標 → 向きの座標 の回転 (3x3)。gravity は胴体座標の重力の向き (立っていれば [0, 0, -1])。"""
    up = -np.asarray(gravity, dtype=np.float64)
    up /= np.linalg.norm(up)
    x = np.array([1.0, 0.0, 0.0]) - up[0] * up
    n = np.linalg.norm(x)
    x = x / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
    return np.stack([x, np.cross(up, x), up])


class LegModel:
    """脚の表 (hip 角 → 車輪の中心, 胴体座標) から 車高 と 胴体の前後の速さ を出す。"""

    def __init__(self, meta):
        t = meta["leg_table"]
        self.h = np.asarray(t["hip"], dtype=np.float64)
        self.w = [np.asarray(t["wheel_R"], dtype=np.float64), np.asarray(t["wheel_L"], dtype=np.float64)]
        self.dw = [np.gradient(w, self.h, axis=0) for w in self.w]
        self.r = float(meta["wheel_radius"])
        self.axis_y = np.array([ax[1] for ax in meta["wheel_axis"]], dtype=np.float64)   # 車輪の関節の軸の胴体 y 成分

    def _interp(self, tabs, hip_q):
        return np.stack([[np.interp(hip_q[i], self.h, tabs[i][:, k]) for k in range(3)] for i in range(2)])

    def wheel_pos(self, hip_q):
        return self._interp(self.w, hip_q)

    def ride_height(self, hip_q, gravity):
        """胴体の原点の, 車輪が触れている床からの高さ (学習の ride_h)。"""
        up = -np.asarray(gravity, dtype=np.float64)
        up /= np.linalg.norm(up)
        p = self.wheel_pos(hip_q)
        return float(np.mean(-(p @ up))) + self.r

    def forward_speed(self, hip_q, hip_dq, wheel_dq, gyro):
        """胴体の原点の前後の速さ (胴体座標の x, m/s)。車輪は滑らずに転がるとする。
        車輪の y まわりの角速度 (床に対して) = 胴体のピッチの角速度 + 軸の y 成分 x 車輪の関節の角速度。+y まわりに回ると前へ進む。"""
        p = self.wheel_pos(hip_q)
        dp = self._interp(self.dw, hip_q) * np.asarray(hip_dq, dtype=np.float64)[:, None]
        w = np.asarray(gyro, dtype=np.float64)
        v_axle = self.r * (w[1] + self.axis_y * np.asarray(wheel_dq, dtype=np.float64))   # 車輪の中心 (床に対して)
        v = v_axle - dp[:, 0] - (w[1] * p[:, 2] - w[2] * p[:, 1])                # 胴体の原点 = 中心 - 脚の動き - ω×p
        return float(np.mean(v))


class Odometry:
    """平面の位置と向き (x, y, th) を 前後の速さ と 鉛直まわりの角速度 で積分する。少し前の姿勢も引ける (カメラの遅れ用)。"""

    def __init__(self, keep_s=1.0):
        self.keep_s = keep_s
        self.reset(0.0)

    def reset(self, t):
        self.x = self.y = self.th = 0.0
        self.hist = collections.deque([(t, 0.0, 0.0, 0.0)])

    def update(self, t, v, wz, dt):
        self.th = wrap(self.th + wz * dt)
        self.x += v * math.cos(self.th) * dt
        self.y += v * math.sin(self.th) * dt
        self.hist.append((t, self.x, self.y, self.th))
        while len(self.hist) > 2 and self.hist[1][0] < t - self.keep_s:
            self.hist.popleft()

    def pose(self):
        return np.array([self.x, self.y, self.th])

    def pose_at(self, t):
        best = min(self.hist, key=lambda h: abs(h[0] - t))
        return np.array(best[1:])


def compose(pose, rel):
    """pose (x, y, th) の座標で rel (x, y, yaw) にあるものを, pose の外の座標で。"""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * rel[0] - s * rel[1], pose[1] + s * rel[0] + c * rel[1], wrap(pose[2] + rel[2])])


def relative(pose, obj):
    """外の座標の obj (x, y, yaw) を pose から見た座標で。"""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = obj[0] - pose[0], obj[1] - pose[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(obj[2] - pose[2])])


@dataclass
class Gate:
    kind: str           # hurdle / slope / jump
    height: float       # m。ハードル: バーの下の端の床からの高さ, 坂: 山の高さ, ジャンプ: 角材の高さ
    cross: float        # m。関門の位置 (タグの並び) からレーンに沿ってこれだけ進んだら越えたとみなす
    tags: dict          # タグの番号 → (レーンの真ん中から左へ m, レーンに沿って前へ m)


def load_course(nav_cfg):
    gates = []
    for g in nav_cfg["course"]:
        tags = {}
        for k, v in g["tags"].items():
            v = v if isinstance(v, (list, tuple)) else [v, 0.0]
            tags[int(k)] = (float(v[0]), float(v[1]))
        gates.append(Gate(g["kind"], float(g["height"]), float(g["cross"]), tags))
    return gates


@dataclass
class TagPose:
    """カメラで見つけたタグ 1 つ。OpenCV のカメラ座標 (x 右, y 下, z 前)。R の列 2 はタグの面から見ている側へ向く。"""
    id: int
    R: np.ndarray
    t: np.ndarray


class Camera2Body:
    """OpenCV のカメラ座標 → 胴体座標。カメラは前を向き, pitch_deg だけ下を向く (下向きが正)。"""

    def __init__(self, pos, pitch_deg=0.0):
        self.pos = np.asarray(pos, dtype=np.float64)
        base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # 胴体 x = カメラ z, y = -x, z = -y
        p = math.radians(pitch_deg)
        ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
        self.R = ry @ base

    def point(self, p_cam):
        return self.pos + self.R @ p_cam

    def vec(self, v_cam):
        return self.R @ v_cam


def gate_from_tag(tag: TagPose, offset, cam: Camera2Body, R_level):
    """タグ 1 つから 関門 (レーンの真ん中) の 向きの座標の (x, y, レーンの向き)。タグの面はロボットの来る方を向く。"""
    p = R_level @ cam.point(np.asarray(tag.t, dtype=np.float64))
    n = R_level @ cam.vec(np.asarray(tag.R, dtype=np.float64)[:, 2])    # タグの面から手前へ
    psi = math.atan2(-n[1], -n[0])                                       # レーンの向き = 面の向きの逆
    f = np.array([math.cos(psi), math.sin(psi)])
    left = np.array([-f[1], f[0]])
    lat, along = offset
    xy = p[:2] - lat * left - along * f
    return np.array([xy[0], xy[1], psi])


class GateTracker:
    """目標の関門の推定 (オドメトリの座標)。学習の _update_estimate と _check_gates の Pi 版。"""

    def __init__(self, gates, cam: Camera2Body, max_tag_dist=2.5):
        self.gates, self.cam, self.max_tag_dist = gates, cam, max_tag_dist
        self.reset()

    def reset(self):
        self.target = 0
        self.pose = None             # 目標の関門 (x, y, レーンの向き), オドメトリの座標
        self.t_seen = -1e9
        self.detected = False        # 今の上位の周期に見えたか
        self.crossed = []            # [(時刻, 関門の番号)]

    @property
    def finished(self):
        return self.target >= len(self.gates)

    def observe(self, t_cap, tags, odom_pose_at_cap, R_level):
        if self.finished:
            return False
        g = self.gates[self.target]
        est = [gate_from_tag(tg, g.tags[tg.id], self.cam, R_level) for tg in tags
               if tg.id in g.tags and np.linalg.norm(tg.t) < self.max_tag_dist]
        if not est:
            return False
        e = np.array(est)
        rel = np.array([e[:, 0].mean(), e[:, 1].mean(), math.atan2(np.sin(e[:, 2]).mean(), np.cos(e[:, 2]).mean())])
        self.pose = compose(odom_pose_at_cap, rel)
        self.t_seen = t_cap
        self.detected = True
        return True

    def relative(self, odom_pose):
        return None if self.pose is None else relative(odom_pose, self.pose)

    def check_cross(self, t, odom_pose):
        """関門の座標でロボットが cross より前に出たら次の関門へ。"""
        if self.finished or self.pose is None:
            return False
        p = relative(self.pose, np.array([*odom_pose[:2], 0.0]))
        if p[0] > self.gates[self.target].cross:
            self.crossed.append((t, self.target))
            self.target += 1
            self.pose, self.t_seen = None, -1e9
            return True
        return False


@dataclass
class NavCommand:
    vx: float
    wz: float
    h: float
    jump: bool
    finished: bool = False


class Navigator:
    """上位の方策。Controller が RUNNING の間 100 Hz で update() を呼び, decimation 回に 1 回 NavCommand を返す。"""

    def __init__(self, policy, nav_cfg, camera=None):
        self.policy = policy
        m = self.meta = policy.meta
        assert m.get("kind") == "nav", f"{policy.path} は上位の方策ではない"
        self.layout = [(n, int(k)) for n, k in m["obs_layout"]]
        self.dec = int(m["decimation"])
        self.leg = LegModel(m)
        self.gates = load_course(nav_cfg)
        cam = nav_cfg.get("camera") or {}
        pos = cam.get("pos", m["camera"]["pos"])
        self.tracker = GateTracker(self.gates, Camera2Body(pos, cam.get("pitch_deg", 0.0)),
                                   max_tag_dist=m["camera"]["range"][1])
        self.camera = camera
        self.odom = Odometry()
        self.a = m["action"]
        self.h_nom, self.head = float(m["nominal_height"]), float(m["head_height"])
        self.active = False
        self.k = 0
        self.last_action = np.zeros(4)
        self.log = []
        self.last_obs = None

    def start(self, t):
        self.tracker.reset()
        self.odom.reset(t)
        self.last_action[:] = 0.0
        self.k = 0
        self.active = True
        if self.camera is not None:
            self.camera.poll()   # 前のフレームは捨てる

    def stop(self):
        self.active = False

    def _gate_obs(self, t):
        tr = self.tracker
        i = min(tr.target, len(self.gates) - 1)
        g = self.gates[i]
        kind = np.zeros(3)
        kind[KIND_INDEX[g.kind]] = 1.0
        hv = (g.height - self.head) * 10.0 if g.kind == "hurdle" else g.height * 20.0
        rel = tr.relative(self.odom.pose())
        seen = rel is not None
        est = rel if seen else np.zeros(3)
        age = min(t - tr.t_seen, 10.0)
        return {"gate_xy": np.clip(est[:2], -4, 4), "gate_yaw": est[2:3], "age": [min(age / 2.0, 1.0)],
                "seen": [float(seen)], "detected": [float(tr.detected)], "kind": kind, "gate_h": [hv]}

    def update(self, t, dt, hip_q, hip_dq, wheel_dq, gyro, gravity, jump_phase):
        """毎周期 (100 Hz)。上位の周期なら NavCommand, それ以外は None。"""
        R_level = level_rotation(gravity)
        v = self.leg.forward_speed(hip_q, hip_dq, wheel_dq, gyro)
        wz = float((R_level @ np.asarray(gyro, dtype=np.float64))[2])
        self.odom.update(t, v, wz, dt)
        if self.camera is not None:
            for t_cap, tags in self.camera.poll():
                self.tracker.observe(t_cap, tags, self.odom.pose_at(t_cap), R_level)
        if self.tracker.check_cross(t, self.odom.pose()) and self.tracker.finished:
            self.active = False
        self.k += 1
        if self.tracker.finished:
            return NavCommand(0.0, 0.0, self.h_nom, False, finished=True)
        if (self.k - 1) % self.dec:
            return None
        src = self._gate_obs(t)
        src.update({"vx": [v * 2.0], "wz": [float(gyro[2]) * 0.5],
                    "ride_h": [(self.leg.ride_height(hip_q, gravity) - self.h_nom) * 10.0],
                    "gravity_xy": np.asarray(gravity, dtype=np.float64)[:2], "jump": [jump_phase],
                    "last_actions": self.last_action})
        obs = np.concatenate([np.asarray(src[n], dtype=np.float64).reshape(-1) for n, _ in self.layout])
        assert obs.shape[0] == self.policy.num_obs
        a = np.clip(self.policy(obs), -1.0, 1.0)
        self.last_action = a
        self.last_obs = obs
        self.tracker.detected = False
        ac = self.a
        cmd = NavCommand(vx=ac["vx"][0] + (a[0] + 1) / 2 * (ac["vx"][1] - ac["vx"][0]),
                         wz=a[1] * ac["wz"],
                         h=ac["height"][0] + (a[2] + 1) / 2 * (ac["height"][1] - ac["height"][0]),
                         jump=bool(a[3] > ac["jump_threshold"]))
        self.log.append(np.concatenate([[t, self.tracker.target], obs, a, [cmd.vx, cmd.wz, cmd.h, float(cmd.jump)]]))
        return cmd
