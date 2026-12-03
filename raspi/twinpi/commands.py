"""PC からの指示 (UDP, JSON 1 行)。tools/teleop.py が送る。

  {"vx": 0.2, "wz": -0.5}        速度指令 (m/s, rad/s)。command_timeout_s 来なければ 0
  {"cmd": "start"}               開始 (キャリブのボタンを短く押すのと同じ)
  {"cmd": "stop"}                止める (モータを切る)
  {"cmd": "calib"}               股関節のキャリブ (脚をいっぱいに縮めて押さえた状態で)
  {"cmd": "status"}              状態を送り返す
返事は送り元へ JSON で返す ({"state": ..., "msg": ...})。
"""
from __future__ import annotations

import json
import socket


class UdpCommands:
    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)
        self.last_addr = None

    def poll(self):
        """届いたメッセージ [dict, ...] を返す (待たない)。"""
        out = []
        while True:
            try:
                data, addr = self.sock.recvfrom(1024)
            except (BlockingIOError, InterruptedError):
                return out
            try:
                msg = json.loads(data.decode())
                if isinstance(msg, dict):
                    self.last_addr = addr
                    out.append(msg)
            except Exception:  # noqa: BLE001
                pass

    def reply(self, obj):
        if self.last_addr is not None:
            try:
                self.sock.sendto(json.dumps(obj).encode(), self.last_addr)
            except OSError:
                pass

    def close(self):
        self.sock.close()


class ScriptedCommands:
    """シミュレーションとテスト用: [(時刻 s, dict), ...] を時刻が来たら出す。"""

    def __init__(self, script, clock):
        self.script = sorted(script, key=lambda x: x[0])
        self.clock = clock
        self.i = 0
        self.replies = []

    def poll(self):
        out = []
        while self.i < len(self.script) and self.clock.now() >= self.script[self.i][0]:
            out.append(self.script[self.i][1])
            self.i += 1
        return out

    def reply(self, obj):
        self.replies.append(obj)

    def close(self):
        pass
