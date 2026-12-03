"""PC (Mac / Linux) のキーボードで TWIN を動かす。Pi の run.py に UDP で送る。

  python3 raspi/tools/teleop.py <Pi の IP アドレス or ホスト名>      (例: twin.local)

キー:
  ↑ / w  前へ (+0.1 m/s)      ↓ / s  後ろへ
  ← / a  左に回る (+0.3 rad/s) → / d  右に回る
  space  速度を 0 に (止まって立つ)
  Enter  開始 (キャリブのボタンを短く押すのと同じ。手で立てて持ってから)
  x      停止 (モータを切る。倒れるので手で受ける)
  c      股関節のキャリブ (脚をいっぱいに縮めて押さえた状態で)
  q      終わり (速度を 0 にしてから)
速度指令は 10 Hz で送り続ける。途切れると Pi は 0.5 s で速度を 0 にする。
"""
import curses
import json
import socket
import sys
import time

PORT = 5005
VX_MAX, WZ_MAX = 0.6, 2.0


def main(stdscr, host):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    addr = (socket.gethostbyname(host), PORT)
    curses.curs_set(0)
    stdscr.nodelay(True)
    vx = wz = 0.0
    status, last_reply = {}, ""
    t_send = t_status = 0.0

    def send(obj):
        sock.sendto(json.dumps(obj).encode(), addr)

    while True:
        k = stdscr.getch()
        if k in (curses.KEY_UP, ord("w")):
            vx = min(VX_MAX, vx + 0.1)
        elif k in (curses.KEY_DOWN, ord("s")):
            vx = max(-VX_MAX, vx - 0.1)
        elif k in (curses.KEY_LEFT, ord("a")):
            wz = min(WZ_MAX, wz + 0.3)
        elif k in (curses.KEY_RIGHT, ord("d")):
            wz = max(-WZ_MAX, wz - 0.3)
        elif k == ord(" "):
            vx = wz = 0.0
        elif k in (10, 13, curses.KEY_ENTER):
            vx = wz = 0.0
            send({"cmd": "start"})
        elif k == ord("x"):
            vx = wz = 0.0
            send({"cmd": "stop"})
        elif k == ord("c"):
            send({"cmd": "calib"})
        elif k == ord("q"):
            send({"vx": 0.0, "wz": 0.0})
            return
        now = time.monotonic()
        if now - t_send > 0.1:
            send({"vx": round(vx, 2), "wz": round(wz, 2)})
            t_send = now
        if now - t_status > 0.5:
            send({"cmd": "status"})
            t_status = now
        try:
            while True:
                data, _ = sock.recvfrom(2048)
                r = json.loads(data.decode())
                if "tilt_deg" in r:
                    status = r
                else:
                    last_reply = f"{r.get('state')}: {r.get('msg')}"
        except (BlockingIOError, InterruptedError):
            pass
        stdscr.erase()
        stdscr.addstr(0, 0, f"TWIN teleop -> {host}:{PORT}   (q で終わり)")
        stdscr.addstr(2, 0, f"指令  vx {vx:+.1f} m/s   wz {wz:+.1f} rad/s")
        stdscr.addstr(3, 0, f"状態  {status.get('state', '?')}  傾き {status.get('tilt_deg', '?')} deg  "
                            f"電池 {status.get('vbat', '?')} V  キャリブ {status.get('calibrated', '?')}")
        stdscr.addstr(4, 0, f"返事  {last_reply}"[:200])
        stdscr.addstr(6, 0, "↑↓ 前後  ←→ 旋回  space 0  Enter 開始  x 停止  c キャリブ")
        stdscr.refresh()
        time.sleep(0.02)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    curses.wrapper(main, sys.argv[1])
