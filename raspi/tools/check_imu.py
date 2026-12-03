"""IMU の向き (config.yaml の imu.R_body_imu) を確かめる。Pi で実行する。

  python3 raspi/tools/check_imu.py

胴体の座標 (x 前, y 左, z 上) に直した値を 10 Hz で表示する。次のようになれば R_body_imu は正しい:
  1. 立てて置く              → grav ≈ ( 0,  0, -1)
  2. 前に倒す (頭を前へ)     → grav_x が + に (前へ 30 deg で約 +0.5)
  3. 左に倒す (左を下へ)     → grav_y が + に
  4. 上から見て左に回す      → gyro_z が +
  5. 頭を前に倒す向きに回す  → gyro_y が +
合わない時は R_body_imu の行を入れ替える / 符号を変える (行 = 胴体の x, y, z をセンサの軸で書いたもの)。
"""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from twinpi.attitude import Mahony  # noqa: E402
from twinpi.config import imu_rotation, load_config  # noqa: E402
from twinpi.sensors import LSM6DSO32  # noqa: E402


def main():
    cfg = load_config()
    R = imu_rotation(cfg)
    imu = LSM6DSO32(cfg["imu"]["bus"], cfg["imu"]["addr"])
    print("ジャイロのずれを測る (2 秒, 動かさない) ...")
    g = []
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end:
        gy, _ = imu.read()
        g.append(R @ gy)
        time.sleep(0.01)
    bias = np.mean(g, axis=0)
    print("bias (rad/s):", np.round(bias, 4), " std:", np.round(np.std(g, axis=0), 4))
    att = Mahony(cfg["imu"]["mahony_kp"], cfg["imu"]["mahony_ki"])
    t_prev, t_print = time.monotonic(), 0.0
    n, t0 = 0, time.monotonic()
    try:
        while True:
            gy, ac = imu.read()
            now = time.monotonic()
            gb, ab = R @ gy - bias, R @ ac
            grav = att.update(gb, ab, now - t_prev)
            t_prev = now
            n += 1
            if now - t_print > 0.1:
                t_print = now
                print(f"grav {np.array2string(grav, precision=2, sign='+')}  "
                      f"gyro {np.array2string(gb, precision=2, sign='+')}  "
                      f"|acc| {np.linalg.norm(ab):5.2f}  tilt {np.degrees(att.tilt()):5.1f} deg  "
                      f"{n / (now - t0):5.0f} Hz", flush=True)
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        imu.close()


if __name__ == "__main__":
    main()
