"""PS5 のコントローラ (DualSense) で操作する。Bluetooth でつなぐ (README の「DualSense」)。

Linux のドライバ (hid-playstation) が出す入力イベントを evdev で読み, PC の teleop と同じ形の指示 (dict) にする:
  {"vx": .., "wz": .., "h": ..}   20 Hz で送り続ける (つながっている間)。途切れると Pi は 0.5 s で止まって立つ
  {"cmd": "toggle"} / {"jump": 1}   ボタンを押した時に 1 回

割り当て (config.yaml の dualsense で変えられる)。移動は左スティックだけ (右スティックは使わない):
  左スティック 上下   前後 (上 = 前)
  左スティック 左右   旋回 (ハンドル。右に倒すと右に回る)。斜めに倒すと弧を描く
  R1 を押している間   速く (最高速度の 100%。離していると slow_ratio)
  L2 (アナログ)       しゃがむ (深く引くほど低く)
  十字 ↑ / ↓          車高を 1 段ずつ上げる / 下げる
  L1                  車高を立ち姿勢の高さに戻す
  ×                   ジャンプ
  △                   自律走行を始める / やめる (run.py --nav の時)
  OPTIONS             開始と停止 (止まっている時は開始: 手で立てて持ってから。走っている時は停止: モータを切るので手で受ける)
"""
from __future__ import annotations

import glob
import threading
import time

import numpy as np

# Linux の入力イベントの番号 (linux/input-event-codes.h)。evdev が無い Mac のテストでも使えるように数字で持つ
EV_KEY, EV_ABS = 0x01, 0x03
ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ, ABS_HAT0X, ABS_HAT0Y = 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x10, 0x11
BTN_SOUTH, BTN_EAST, BTN_NORTH, BTN_WEST = 0x130, 0x131, 0x133, 0x134
BTN_TL, BTN_TR, BTN_TL2, BTN_TR2, BTN_SELECT, BTN_START, BTN_MODE = 0x136, 0x137, 0x138, 0x139, 0x13A, 0x13B, 0x13C
BUTTONS = {"cross": BTN_SOUTH, "circle": BTN_EAST, "triangle": BTN_NORTH, "square": BTN_WEST, "l1": BTN_TL,
           "r1": BTN_TR, "l2": BTN_TL2, "r2": BTN_TR2, "create": BTN_SELECT, "options": BTN_START, "ps": BTN_MODE}


class DualSenseMapper:
    """入力イベント → 指示。ハードウェアに触らないのでテストできる。"""

    def __init__(self, cfg: dict, meta: dict):
        d = cfg["dualsense"]
        self.d = d
        rng = meta["command_ranges"]
        self.vx_max = min(float(d["vx_max"]), float(rng["lin_vel_x"][1]))
        self.wz_max = min(float(d["wz_max"]), float(rng["yaw_rate"][1]))
        self.has_h = "height" in meta.get("command_names", [])
        self.has_jump = "jump" in meta.get("command_names", [])
        self.h_nom = float(meta.get("nominal_height", 0.17))
        self.h_lo, self.h_hi = meta["height_range"] if self.has_h else (self.h_nom, self.h_nom)
        self.h_base = self.h_nom      # 十字キーで決める普段の車高
        self.abs = {ABS_X: 128, ABS_Y: 128, ABS_RX: 128, ABS_RY: 128, ABS_Z: 0, ABS_RZ: 0}
        self.keys = set()
        self.events = []

    def _stick(self, code):
        v = (self.abs.get(code, 128) - 128) / 127.0
        dz = self.d["deadzone"]
        if abs(v) < dz:
            return 0.0
        return float(np.clip((abs(v) - dz) / (1 - dz), 0, 1) * np.sign(v))

    def handle(self, etype, code, value):
        if etype == EV_ABS:
            if code == ABS_HAT0Y and value != 0 and self.has_h:   # 十字 ↑ は -1
                step = self.d["height_step"] * (-value)
                self.h_base = float(np.clip(self.h_base + step, self.h_lo, self.h_hi))
            else:
                self.abs[code] = value
        elif etype == EV_KEY:
            if value == 1:
                self.keys.add(code)
                b = self.d["buttons"]
                if code == BUTTONS[b["toggle"]]:
                    self.events.append({"cmd": "toggle"})
                elif code == BUTTONS[b["jump"]] and self.has_jump:
                    self.events.append({"jump": 1})
                elif "nav" in b and code == BUTTONS[b["nav"]]:
                    self.events.append({"cmd": "nav"})
                elif code == BUTTONS[b["height_reset"]]:
                    self.h_base = self.h_nom
            elif value == 0:
                self.keys.discard(code)

    def command(self):
        """今の速度指令と車高 {"vx", "wz", "h"}。"""
        fast = BUTTONS[self.d["buttons"]["fast"]] in self.keys
        k = 1.0 if fast else float(self.d["slow_ratio"])
        vx = -self._stick(ABS_Y) * self.vx_max * k          # 上に倒すと ABS_Y が小さくなる
        wz = -self._stick(ABS_X) * self.wz_max * k          # 左スティックを右に倒すと右回り (wz が -)
        msg = {"vx": round(vx, 3), "wz": round(wz, 3)}
        if self.has_h:
            crouch = float(np.clip(self.abs.get(ABS_Z, 0) / 255.0, 0, 1))   # L2 を引いた量
            msg["h"] = round(self.h_base - crouch * (self.h_base - self.h_lo), 4)
        return msg

    def take_events(self):
        out, self.events = self.events, []
        return out


class DualSense:
    """evdev で DualSense を読む (スレッド)。つながっていない間は何も出さない。抜けたら探し直す。"""
    NAME = "DualSense Wireless Controller"

    def __init__(self, cfg, meta, clock=time.monotonic):
        self.map = DualSenseMapper(cfg, meta)
        self.clock = clock
        self.period = 1.0 / float(cfg["dualsense"]["send_hz"])
        self.lock = threading.Lock()
        self.connected = False
        self.dev = None
        self.t_send = 0.0
        self.color = (0, 0, 255)       # 最後に知らされた状態の色 (つないだ時に出す)
        self._stop = False
        self._th = threading.Thread(target=self._run, name="dualsense", daemon=True)
        self._th.start()

    def _find(self):
        import evdev
        for path in evdev.list_devices():
            try:
                d = evdev.InputDevice(path)
            except OSError:
                continue
            caps = d.capabilities()
            if self.NAME in d.name and "Motion" not in d.name and "Touchpad" not in d.name \
                    and BTN_SOUTH in caps.get(EV_KEY, []):
                return d
            d.close()
        return None

    def _run(self):
        while not self._stop:
            try:
                self.dev = self._find()
            except Exception:  # noqa: BLE001  evdev が無い, 権限が無い
                self.dev = None
            if self.dev is None:
                time.sleep(1.0)
                continue
            print(f"[dualsense] つながった: {self.dev.path}", flush=True)
            self.connected = True
            self.set_lightbar(self.color)
            try:
                for ev in self.dev.read_loop():
                    if self._stop:
                        break
                    with self.lock:
                        self.map.handle(ev.type, ev.code, ev.value)
            except OSError:
                pass  # 切れた (電源を切った, 遠くへ行った)
            print("[dualsense] 切れた", flush=True)
            self.connected = False
            with self.lock:  # 切れた時に押していたものは離したことにする
                self.map.keys.clear()
                self.map.abs.update({ABS_X: 128, ABS_Y: 128, ABS_RX: 128, ABS_RY: 128, ABS_Z: 0, ABS_RZ: 0})

    def poll(self):
        if not self.connected:
            return []
        with self.lock:
            out = self.map.take_events()
            now = self.clock()
            if now - self.t_send >= self.period:
                self.t_send = now
                out.append(self.map.command())
        return out

    def reply(self, obj):
        st = obj.get("state")
        color = {"RUNNING": (0, 255, 0), "IDLE": (0, 0, 255), "NEED_CALIB": (255, 160, 0),
                 "ESTOP": (255, 0, 0), "FAULT": (255, 0, 0)}.get(st)
        if color:
            self.color = color
            if self.connected:
                self.set_lightbar(color)

    def set_lightbar(self, rgb):
        """ライトバーの色 (状態の表示)。/sys/class/leds に書く権限が無ければ何もしない (README の udev の設定)。"""
        for led in glob.glob("/sys/class/leds/input*:rgb:indicator"):
            try:
                with open(f"{led}/multi_intensity", "w") as f:
                    f.write(" ".join(str(int(c)) for c in rgb))
                with open(f"{led}/brightness", "w") as f:
                    f.write("255")
            except OSError:
                pass

    def close(self):
        self._stop = True
        if self.dev is not None:
            try:
                self.dev.close()
            except Exception:  # noqa: BLE001
                pass


class MultiCommands:
    """複数の入口 (UDP と DualSense) をまとめる。返事は全部に返す。"""

    def __init__(self, sources):
        self.sources = [s for s in sources if s is not None]

    def poll(self):
        out = []
        for s in self.sources:
            out += s.poll()
        return out

    def reply(self, obj):
        for s in self.sources:
            s.reply(obj)

    def close(self):
        for s in self.sources:
            s.close()
