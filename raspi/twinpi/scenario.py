"""シミュレーションで「人がする操作」を時刻で並べたもの (run.py --sim, テスト, 録画で共通)。

操作は実機と同じ入口 (キャリブのボタン, PC からの指示, 緊急停止) から入れる。
"""
from __future__ import annotations

# (時刻 s, 操作, 引数)。操作:
#   hold / release      手で胴体を立てて持つ / 離す
#   hip_push            脚を縮める向きに手で押す (N·m, 0 で離す)
#   btn_down / btn_up   キャリブのボタン
#   udp                 PC からの指示 (dict)
#   estop / estop_off   緊急停止を押す / 解除する
#   push                胴体を押す ((fx, fy, fz) N, 0.1 s)
FULL = [
    (0.0, "hold", None),
    # 起動: 動かさずにジャイロのずれを測る (2 s)。キャリブが無いので NEED_CALIB
    (2.6, "hip_push", 0.6),           # 脚をいっぱいに縮める
    (3.0, "btn_down", None),          # キャリブのボタンを 3 秒押す
    (6.2, "btn_up", None),
    (6.3, "hip_push", 0.0),
    (7.0, "btn_down", None),          # 短く押して開始 (手で立てて持ったまま)
    (7.15, "btn_up", None),
    (7.3, "release", None),           # 動き出したら手を離す
    (9.0, "udp", {"vx": 0.4, "wz": 0.0}),
    (12.0, "udp", {"vx": 0.0, "wz": 0.0}),
    (13.5, "push", (4.0, 0.0, 0.0)),  # 前から押す
    (15.5, "udp", {"vx": 0.0, "wz": 1.5}),
    (18.0, "udp", {"vx": -0.3, "wz": 0.0}),
    (20.5, "udp", {"vx": 0.3, "wz": -1.0}),
    (23.0, "udp", {"vx": 0.0, "wz": 0.0}),
    (24.0, "push", (0.0, 4.0, 0.0)),  # 横から押す
    (26.0, "estop", None),            # 緊急停止: モータが切れて倒れる
    (28.0, "hold", None),             # 起こして持つ
    (29.0, "estop_off", None),        # 解除しただけでは動かない (IDLE)
    (31.0, "udp", {"cmd": "start"}),  # PC から開始
    (31.2, "release", None),
    (35.0, "udp", {"cmd": "stop"}),   # 止める (モータが切れて倒れる)
]
FULL_DURATION = 36.0

# 車高とジャンプの指令がある方策 (drive) 用。DualSense と同じ指示 (h, jump) を UDP の形で入れる
DRIVE = [
    (0.0, "hold", None),
    (2.6, "hip_push", 0.6),
    (3.0, "btn_down", None),
    (6.2, "btn_up", None),
    (6.3, "hip_push", 0.0),
    (7.0, "btn_down", None),
    (7.15, "btn_up", None),
    (7.3, "release", None),
    (9.0, "udp", {"vx": 0.3, "wz": 0.0}),
    (11.0, "udp", {"vx": 0.3, "wz": -1.0}),            # ハンドルを右に切る
    (13.0, "udp", {"vx": 0.0, "wz": 0.0, "h": 0.14}),  # しゃがむ
    (15.0, "udp", {"vx": 0.0, "wz": 0.0, "h": 0.19}),  # 伸びる
    (17.0, "udp", {"vx": 0.0, "wz": 0.0, "h": 0.173}),
    (18.0, "udp", {"jump": 1}),                        # その場でジャンプ
    (20.5, "udp", {"vx": 0.3, "wz": 0.0}),
    (21.5, "udp", {"jump": 1}),                        # 走りながらジャンプ
    (23.5, "udp", {"vx": -0.3, "wz": 1.0}),
    (25.5, "udp", {"vx": 0.0, "wz": 0.0}),
    (26.0, "push", (4.0, 0.0, 0.0)),
    (28.0, "udp", {"jump": 1}),
    (30.5, "udp", {"cmd": "toggle"}),                  # DualSense の OPTIONS (走っている時は停止)
]
DRIVE_DURATION = 31.5

# 自律走行 (上位の方策 + AprilTag)。開始まで DRIVE と同じ, あとは {"cmd": "nav"} だけ (DualSense の △ と同じ)
NAV = DRIVE[:8] + [
    (9.0, "udp", {"cmd": "nav"}),
]
NAV_DURATION = 45.0

# udp の速度指令は 0.5 s 来ないと 0 になるので, 同じ指令を送り続ける (teleop.py と同じ)
UDP_REPEAT_S = 0.1


class Scenario:
    def __init__(self, events, world, gpio_mock, commands):
        self.ev = sorted(events, key=lambda e: e[0])
        self.world, self.gpio, self.cmds = world, gpio_mock, commands
        self.i = 0
        self.last_udp = None
        self.t_udp = -1e9
        self.release_pending = False

    def apply(self, t, ctrl_state):
        w = self.world
        while self.i < len(self.ev) and t >= self.ev[self.i][0]:
            _, op, arg = self.ev[self.i]
            self.i += 1
            if op == "hold":
                w.hold_pose = (w.d.qpos[:3].copy(), w.hold_pose[1])
                w.hold_pose[0][2] = w.m.body_pos[w.base][2] + 0.002
                w.hold = True
            elif op == "release":
                self.release_pending = True
            elif op == "hip_push":
                w.hip_push = float(arg)
            elif op == "btn_down":
                self.gpio.cal_pressed = True
            elif op == "btn_up":
                self.gpio.cal_pressed = False
            elif op == "udp":
                self.cmds.inject(dict(arg))
                if "vx" in arg or "wz" in arg:
                    self.last_udp = dict(arg)
                    self.t_udp = t
            elif op == "estop":
                w.power_ok = False
            elif op == "estop_off":
                w.power_ok = True
            elif op == "push":
                w.push(arg, 0.1)
        # 手を離すのは RUNNING になってから (なっていなければ持ったまま)
        if self.release_pending and ctrl_state == "RUNNING":
            w.hold = False
            self.release_pending = False
        if self.last_udp is not None and t - self.t_udp >= UDP_REPEAT_S:
            self.cmds.inject(dict(self.last_udp))
            self.t_udp = t


class InjectCommands:
    """シミュレーションの PC 役。inject() で入れたものを次の poll() で返す。"""

    def __init__(self):
        self.q = []
        self.replies = []

    def inject(self, msg):
        self.q.append(msg)

    def poll(self):
        out, self.q = self.q, []
        return out

    def reply(self, obj):
        self.replies.append(obj)

    def close(self):
        pass
