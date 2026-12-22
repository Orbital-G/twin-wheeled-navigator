"""MKS ESP32 FOC (1 枚 = 片脚の股関節と車輪) との通信。

MksLink はバイト列の出入り口 (transport) を差し替えられる:
  SerialTransport : 実機 (USB シリアル)。受信はスレッドで読み続け, 最新の STATE だけ持つ
  sim.FakeMks     : シミュレーション (同じ形のバイト列をやり取りする)
"""
from __future__ import annotations

import glob
import os
import threading
import time

from . import protocol as P


class MksLink:
    def __init__(self, transport, name="?", clock=time.monotonic):
        self.tr = transport
        self.name = name
        self.clock = clock         # 受けた時刻を測る時計 (シミュレーションではシミュレーションの時刻)
        self.parser = P.Parser()
        self.lock = threading.Lock()
        self.state: P.State | None = None
        self.t_state = 0.0         # 最後に STATE を受けた時刻 (time.monotonic)
        self.info: P.Info | None = None
        self.t_info = 0.0
        self.seq = 0
        self.logs = []             # MKS から来た文字列 (最後の 50 行)
        self.n_state = 0

    # ---------------------------------------------------------------- 受信
    def feed(self, data: bytes):
        for t, p in self.parser.feed(data):
            now = self.clock()
            try:
                if t == P.T_STATE:
                    st = P.unpack_state(p)
                    with self.lock:
                        self.state, self.t_state = st, now
                        self.n_state += 1
                elif t == P.T_INFO:
                    with self.lock:
                        self.info, self.t_info = P.unpack_info(p), now
                elif t == P.T_LOG:
                    self.logs = (self.logs + [p.decode(errors="replace")])[-50:]
            except Exception:  # 長さの合わないフレーム (版の違い) は捨てる
                self.parser.crc_errors += 1

    def latest(self):
        """(State, 受けてからの秒数)。まだ無ければ (None, inf)。"""
        with self.lock:
            if self.state is None:
                return None, float("inf")
            return self.state, self.clock() - self.t_state

    # ---------------------------------------------------------------- 送信
    def hello(self):
        self.tr.write(P.frame(P.T_HELLO))

    def configure(self, motors, stream_hz, watchdog_ms):
        self.tr.write(P.pack_config(motors, stream_hz, watchdog_ms))

    def command(self, enable_mask, cmds):
        self.seq = (self.seq + 1) & 0xFFFF
        self.tr.write(P.pack_command(self.seq, enable_mask, cmds))

    def set_side(self, side: str):
        self.tr.write(P.frame(P.T_SET_SIDE, side.encode()[:1]))

    def wait_info(self, timeout=1.0, retries=3):
        for _ in range(retries):
            t0 = self.clock()
            self.hello()
            while self.clock() - t0 < timeout:
                with self.lock:
                    if self.info is not None and self.t_info >= t0:
                        return self.info
                self.tr.poll(0.01)
        return None

    def close(self):
        self.tr.close()


class SerialTransport:
    """pyserial で USB シリアルを開き, 受信スレッドで link.feed に流す。"""

    def __init__(self, port, baud=P.BAUD):
        import serial  # pyserial
        self.port = port
        self.ser = serial.Serial(port, baud, timeout=0.005, write_timeout=0.02)
        # ESP32 は DTR/RTS で再起動するボードがあるので触らない
        try:
            self.ser.dtr = False
            self.ser.rts = False
        except Exception:
            pass
        self.link = None
        self._stop = False
        self._th = None
        self.rx_errors = 0

    def attach(self, link: MksLink):
        self.link = link
        self._th = threading.Thread(target=self._run, name=f"mks-rx-{self.port}", daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop:
            try:
                data = self.ser.read(max(1, self.ser.in_waiting))
            except Exception:
                self.rx_errors += 1
                time.sleep(0.01)
                continue
            if data and self.link is not None:
                self.link.feed(data)

    def write(self, data: bytes):
        try:
            self.ser.write(data)
        except Exception:
            self.rx_errors += 1

    def poll(self, dt):
        time.sleep(dt)  # 受信はスレッドがしている

    def close(self):
        self._stop = True
        if self._th:
            self._th.join(timeout=0.5)
        self.ser.close()


def candidate_ports():
    """MKS がつながっていそうなポート。by-path (挿した USB の口で決まる名前) を優先。"""
    ports = sorted(glob.glob("/dev/serial/by-path/*"))
    # Debian 13 (trixie) の udev は同じ口に usb- と usbv2- の 2 つの名前を作る。同じ実体は 1 つだけにする
    # (開くたびに MKS V2.0 が再起動するので, 2 回開くと最初の link が死ぬ)
    seen, uniq = set(), []
    for p in ports:
        real = os.path.realpath(p)
        if real not in seen:
            seen.add(real)
            uniq.append(p)
    return uniq or sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))


# MKS V2.0 はポートを開くと (CH340 の DTR/RTS で) 再起動し, initFOC を終えてから返事をする。数秒待つ
BOOT_WAIT_S = 6.0


def open_links(ports=None, timeout=BOOT_WAIT_S):
    """各ポートで HELLO を送り, MKS が答えた side ('R' / 'L') で振り分ける。{'R': link, 'L': link}"""
    found, unknown = {}, []
    for port in (ports or candidate_ports()):
        try:
            tr = SerialTransport(port)
        except Exception as e:  # noqa: BLE001
            print(f"[mks] {port}: 開けない ({e})")
            continue
        link = MksLink(tr, name=port)
        tr.attach(link)
        info = link.wait_info(timeout=timeout)
        if info is None:
            print(f"[mks] {port}: 返事なし")
            link.close()
            continue
        if info.protocol != P.PROTOCOL_VERSION:
            print(f"[mks] {port}: 通信の版が違う (MKS {info.protocol}, Pi {P.PROTOCOL_VERSION})。ファームを書き直す")
            link.close()
            continue
        link.name = f"MKS-{info.side} ({port})"
        if info.side in ("R", "L") and info.side not in found:
            found[info.side] = link
        else:
            unknown.append(link)
        print(f"[mks] {port}: side={info.side} fw={info.fw_version} boot={info.boot_id:08x}")
    return found, unknown
