"""TWIN の目を Pi 4 から光らせる (I2C1, 目の XIAO は 0x49)。

制御のループを止めないよう, 送る仕事は別のスレッドで回す。I2C が失敗しても例外を外へ出さず, 次の送信で回復する。
0.5 秒ごとに PING を送るので, Pi が止まると目は 2 秒で「Pi と話せない」表示 (赤のふわっと) になる。

使い方:
    from eye import Eye
    eye = Eye()                      # /dev/i2c-1
    eye.base("breathe", (0, 80, 255), period=2.0)   # ふだん: 青の呼吸
    eye.event("blink", (0, 255, 0), period=0.3, count=3)   # タスク成功: 緑の点滅 3 回して戻る
    eye.leds([(255, 0, 0), (0, 255, 0), (0, 0, 255)])       # 3 つを別の色で
    eye.brightness(60)
    eye.close()
必要: pip install smbus2 (Pi の config.txt で dtparam=i2c_arm=on, I2C は 100 kHz のまま)
"""
import queue
import threading
import time

from smbus2 import SMBus

ADDR = 0x49
MODES = {"off": 0, "solid": 1, "blink": 2, "breathe": 3, "scan": 4}


class Eye:
    def __init__(self, bus=1, addr=ADDR, ping_s=0.5):
        self.addr, self.ping_s = addr, ping_s
        self.bus = SMBus(bus)
        self.q = queue.Queue(maxsize=32)
        self.errors = 0
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    # ---- 送る物 ----
    def base(self, mode, rgb=(0, 0, 0), period=1.0):
        """ふだんの表示。mode は off, solid, blink, breathe, scan。period は 1 回の秒 (0.01〜2.55)"""
        self._put(0x01, [MODES[mode], *self._rgb(rgb), self._per(period)])

    def event(self, mode, rgb=(255, 255, 255), period=0.3, count=3):
        """一時の表示を count 回出してから base に戻る (成功, 失敗, 注意など)"""
        self._put(0x02, [MODES[mode], *self._rgb(rgb), self._per(period), max(0, min(255, int(count)))])

    def leds(self, rgbs):
        """3 つ (上から) を別の色で点けっぱなし"""
        d = []
        for c in rgbs[:3]:
            d += self._rgb(c)
        self._put(0x03, d + [0] * (9 - len(d)))

    def brightness(self, v):
        self._put(0x04, [max(0, min(255, int(v)))])

    def status(self):
        """1 バイト読む (版と受け取った数)。読み出しは不安定になりやすいので, 確認の時だけ使う"""
        try:
            return self.bus.read_byte(self.addr)
        except OSError:
            self.errors += 1
            return None

    def close(self):
        self._stop.set()
        self.th.join(timeout=1.0)
        self.bus.close()

    # ---- 中 ----
    @staticmethod
    def _rgb(c):
        return [max(0, min(255, int(x))) for x in c]

    @staticmethod
    def _per(s):
        return max(1, min(255, int(round(s * 100))))

    def _put(self, cmd, data):
        try:
            self.q.put_nowait((cmd, data))
        except queue.Full:                    # 詰まったら古いのを捨てる
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            self.q.put_nowait((cmd, data))

    def _send(self, cmd, data):
        for _ in range(3):
            try:
                if data:
                    self.bus.write_i2c_block_data(self.addr, cmd, data)
                else:
                    self.bus.write_byte(self.addr, cmd)
                return True
            except OSError:
                self.errors += 1
                time.sleep(0.005)
        return False

    def _run(self):
        last = 0.0
        while not self._stop.is_set():
            try:
                cmd, data = self.q.get(timeout=0.05)
                self._send(cmd, data)
                last = time.monotonic()
            except queue.Empty:
                pass
            if time.monotonic() - last > self.ping_s:
                self._send(0x05, [])
                last = time.monotonic()


if __name__ == "__main__":
    eye = Eye()
    eye.brightness(80)
    eye.base("breathe", (0, 80, 255), period=2.0)
    time.sleep(3)
    print("成功の点滅")
    eye.event("blink", (0, 255, 0), period=0.3, count=3)
    time.sleep(2)
    print("失敗の点滅")
    eye.event("blink", (255, 0, 0), period=0.15, count=6)
    time.sleep(2)
    eye.leds([(255, 0, 0), (0, 255, 0), (0, 0, 255)])
    time.sleep(2)
    print("status", eye.status(), "errors", eye.errors)
    eye.close()
