"""MKS ESP32 FOC との通信, モータとエンコーダの向きを確かめる。Pi で実行する (run.py は止めておく)。

  python3 raspi/tools/check_mks.py                         # 見つかった MKS と side を表示
  python3 raspi/tools/check_mks.py --port /dev/ttyUSB0 --set-side R   # その MKS を右脚にする (保存される)
  python3 raspi/tools/check_mks.py --watch                 # 関節の角度と角速度を表示 (モータは切ったまま)
  python3 raspi/tools/check_mks.py --wheel-test 0.03       # 車輪に小さなトルクを 1 秒 (車輪を浮かせて!)
  python3 raspi/tools/check_mks.py --hip-hold              # 股関節を今の角度で弱く保持 (手で押してばねになるか)
  python3 raspi/tools/check_mks.py --clear-align --port ... # 保存したモータの電気角の原点を消す (モータを替えた時)

--watch で確かめること (config.yaml の mks.*.sign が正しいか):
  - 脚を縮める (車輪を胴体に近づける) と hip の dq が + / キャリブ済みなら q が増える (上の端 +0.70)
  - ロボットを前へ転がす (車輪が前に回る) と wheel の dq が +
  合わなければその side の sign を -1 倍にする。
--wheel-test の向き: + のトルクで車輪が「前へ進む向き」に回れば正しい (モータの電流の向きとファームの sign)。
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from twinpi import protocol as P  # noqa: E402
from twinpi.config import SIDES, hip_window_lo, load_calib, load_config, policy_path  # noqa: E402
from twinpi.mks import BOOT_WAIT_S, MksLink, SerialTransport, open_links  # noqa: E402
from twinpi.policy import NumpyPolicy  # noqa: E402
from twinpi.robot import Robot  # noqa: E402


class _NoDev:
    def read(self):
        raise RuntimeError

    def close(self):
        pass


class _Clock:
    def now(self):
        return time.monotonic()


def show_flags(f):
    names = [n for n, b in [("CONFIGURED", P.F_CONFIGURED), ("ENABLED", P.F_ENABLED), ("WATCHDOG", P.F_WATCHDOG),
                            ("SENSOR_ERR", P.F_SENSOR_ERR), ("DRIVER_ERR", P.F_DRIVER_ERR),
                            ("OVERCURRENT", P.F_OVERCURRENT)] if f & b]
    return "|".join(names) or "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--set-side", choices=["R", "L"])
    ap.add_argument("--clear-align", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--wheel-test", type=float, default=None, help="N·m (0.05 以下にする)")
    ap.add_argument("--hip-hold", action="store_true")
    a = ap.parse_args()
    cfg = load_config()

    if a.set_side or a.clear_align:
        if not a.port:
            sys.exit("--port を指定する (python3 raspi/tools/check_mks.py で一覧)")
        tr = SerialTransport(a.port)
        link = MksLink(tr, a.port)
        tr.attach(link)
        if a.clear_align:
            link.wait_info(timeout=BOOT_WAIT_S)   # 開いた時の再起動を待つ
            tr.write(P.frame(P.T_CLEAR_ALIGN))
            time.sleep(0.2)
            tr.write(P.frame(P.T_REBOOT))
            print("消して再起動した。起動の時にモータが少し回る (脚と車輪を浮かせておく)")
        if a.set_side:
            if link.wait_info(timeout=BOOT_WAIT_S) is None:   # 開いた時の再起動を待ってから送る
                sys.exit("返事なし")
            link.set_side(a.set_side)
            time.sleep(0.3)
            info = link.wait_info()
            print("side =", info.side if info else "?")
        link.close()
        return

    links, unknown = open_links([a.port] if a.port else None)
    for u in unknown:
        print(f"  {u.name}: side が未設定。--port {u.tr.port} --set-side R/L で決める")
    if not (a.watch or a.wheel_test is not None or a.hip_hold):
        for s, l in links.items():
            st, age = l.latest()
            print(f"  {s}: {l.name}  flags={show_flags(st.flags) if st else '?'}")
        return
    if set(links) != set(SIDES):
        sys.exit(f"MKS が 2 枚そろっていない: {sorted(links)}")

    policy = NumpyPolicy(policy_path(cfg))
    robot = Robot(cfg, policy.meta, links, _NoDev(), None, None, _Clock())
    calib = load_calib(cfg)
    robot.calib = calib
    for s in SIDES:
        robot._send_config(s)
    time.sleep(0.2)
    print("キャリブ:", "あり" if calib else "なし (q は窓 [%.2f, ...) で決めた仮の値)" % hip_window_lo(
        policy.meta["hip_range"][0], cfg["mks"]["hip"]["sensor_gear"]))

    def line():
        s = robot.read()
        return (f"hip q {s.hip_q.round(3)} dq {s.hip_dq.round(2)} raw {s.hip_raw.round(3)} | "
                f"wheel dq {s.wheel_dq.round(2)} | tau hip {s.hip_tau.round(2)} wheel {s.wheel_tau.round(3)} | "
                f"flags {[show_flags(int(f)) for f in s.mks_flags]} age {(s.mks_age * 1e3).round(0)} ms")

    try:
        if a.wheel_test is not None:
            tau = max(-0.05, min(0.05, a.wheel_test))
            input(f"車輪を浮かせて Enter (両輪に {tau:+.3f} N·m を 1 秒) ")
            t_end = time.monotonic() + 1.0
            while time.monotonic() < t_end:
                for s in SIDES:  # 股関節は切ったまま, 車輪だけ
                    robot.links[s].command(0b10, [P.MotorCommand(), P.MotorCommand(tau, 0, 0, 0)])
                time.sleep(0.01)
                print(line(), end="\r")
            robot.write(False)
            print("\n+ のトルクで両輪とも前へ回ったか (wheel dq が + か) を見る")
        elif a.hip_hold:
            if not calib:
                sys.exit("先にキャリブ (run.py でキャリブのボタンを長押し)")
            s0 = robot.read()
            input(f"股関節を今の角度 {s0.hip_q.round(2)} で kp=2 で保持する。Enter で開始, Ctrl-C で終わり ")
            while True:
                for i, s in enumerate(SIDES):
                    robot.links[s].command(0b01, [P.MotorCommand(float(s0.hip_q[i]), 2.0, 0.1, 0.0),
                                                  P.MotorCommand()])
                time.sleep(0.01)
                print(line(), end="\r")
        else:
            while True:
                for s in SIDES:  # モータは切ったまま, 0 の指令を送り続ける
                    robot.links[s].command(0, [P.MotorCommand(), P.MotorCommand()])
                print(line(), end="\r")
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        robot.write(False)
        for l in links.values():
            l.close()
        print()


if __name__ == "__main__":
    main()
