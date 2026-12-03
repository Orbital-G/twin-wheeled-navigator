"""統合基板の GPIO (BCM 番号)。

  GPIO26 (37 番) ESTOP_PI  入力: 1 = モータに電源あり, 0 = 緊急停止 (押した / 線が抜けた)
  GPIO5  (29 番) CAL       入力: 0 = キャリブのボタンを押している (内部プルアップ)
  GPIO4  (7 番)  PWR_BTN   入力: 1 = 電源ボタンを押している (power.py が見る)
  GPIO17 (11 番) PWR_KILL  出力: 1 で電源を切る (config.txt の gpio-poweroff が使う。ここでは触らない)
  GPIO24 (18 番) STATUS    出力: 青の LED

Raspberry Pi 以外 (Mac でのシミュレーション) では MockGpio を使う。
"""
from __future__ import annotations

import threading
import time

PIN_ESTOP, PIN_CAL, PIN_PWR_BTN, PIN_STATUS = 26, 5, 4, 24


class Button:
    """押した長さで short / long を返す。poll() を周期的に呼ぶ。"""

    def __init__(self, read_pressed, long_s=3.0, debounce_s=0.03):
        self.read = read_pressed
        self.long_s, self.deb = long_s, debounce_s
        self.t_down = None
        self.long_fired = False

    def poll(self, now=None):
        """'short' (離した時), 'long' (押したまま long_s 経った時), None"""
        now = time.monotonic() if now is None else now
        p = self.read()
        if p and self.t_down is None:
            self.t_down, self.long_fired = now, False
        elif p and not self.long_fired and now - self.t_down >= self.long_s:
            self.long_fired = True
            return "long"
        elif not p and self.t_down is not None:
            dt = now - self.t_down
            self.t_down = None
            if not self.long_fired and dt >= self.deb:
                return "short"
        return None


class Led:
    """パターン: 'off', 'on', 'slow' (1 Hz), 'fast' (5 Hz), 'double' (2 回ずつ点滅)。スレッドで点滅する。"""
    PATTERNS = {"off": [(0, 1.0)], "on": [(1, 1.0)], "slow": [(1, 0.5), (0, 0.5)], "fast": [(1, 0.1), (0, 0.1)],
                "double": [(1, 0.1), (0, 0.15), (1, 0.1), (0, 0.65)]}

    def __init__(self, write):
        self.write = write
        self.pattern = "off"
        self._stop = False
        self._th = threading.Thread(target=self._run, name="status-led", daemon=True)
        self._th.start()

    def set(self, pattern):
        self.pattern = pattern

    def _run(self):
        while not self._stop:
            for v, dt in self.PATTERNS.get(self.pattern, [(0, 0.5)]):
                self.write(v)
                time.sleep(dt)

    def close(self):
        self._stop = True
        self._th.join(timeout=1.5)
        self.write(0)


class PiGpio:
    def __init__(self):
        from gpiozero import DigitalInputDevice, DigitalOutputDevice
        self._estop = DigitalInputDevice(PIN_ESTOP, pull_up=None, active_state=True)  # 基板で決まる電圧を読む
        self._cal = DigitalInputDevice(PIN_CAL, pull_up=True)                          # 押すと 0 → active
        self._led = DigitalOutputDevice(PIN_STATUS)
        self.cal = Button(lambda: bool(self._cal.value))
        self.led = Led(lambda v: self._led.on() if v else self._led.off())

    def motor_power_ok(self) -> bool:
        return bool(self._estop.value)

    def close(self):
        self.led.close()
        for d in (self._estop, self._cal, self._led):
            d.close()


class MockGpio:
    """シミュレーション用。テストや run.py --sim からボタンと緊急停止を操作できる。"""

    def __init__(self):
        self.estop_ok = True
        self.cal_pressed = False
        self.cal = Button(lambda: self.cal_pressed)
        self.led_pattern = "off"
        self.led = type("L", (), {"set": lambda _s, p: setattr(self, "led_pattern", p), "close": lambda _s: None})()

    def motor_power_ok(self) -> bool:
        return self.estop_ok

    def close(self):
        pass


def open_gpio(mock=False):
    if mock:
        return MockGpio()
    return PiGpio()
