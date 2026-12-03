"""姿勢の推定 (Mahony の相補フィルタ)。ジャイロを積分し, 加速度で重力の向きへゆっくり引き戻す。

方策が使うのは「胴体座標で見た重力の向き」だけ (向き = yaw は使わない)。
加速度だけで重力を出すと, 車輪で加減速した時に傾いたと見誤るので, ジャイロと合わせる。
"""
from __future__ import annotations

import numpy as np


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _rotate_world_to_body(q, v):
    """v (世界座標) を胴体座標に。q は胴体 → 世界の回転 (w, x, y, z)。"""
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


class Mahony:
    def __init__(self, kp=1.0, ki=0.02, acc_window=(0.85, 1.15)):
        """kp: 加速度で引き戻す強さ (1/s)。ki: ジャイロのずれ (バイアス) の推定。
        acc_window: |加速度| / g がこの範囲の外 (ぶつかった, 跳ねた) の時は加速度を使わない。"""
        self.kp, self.ki, self.win = kp, ki, acc_window
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.bias = np.zeros(3)
        self.initialized = False

    def reset_from_acc(self, acc):
        """静止している時の加速度から傾きを決める (yaw は 0)。"""
        a = np.asarray(acc, dtype=np.float64)
        a = a / np.linalg.norm(a)          # 静止時は「上向き」(= -重力) を指す
        # 胴体の z 軸を a に合わせる最小の回転
        z = np.array([0.0, 0.0, 1.0])
        v = np.cross(a, z)                 # body の a を world の z へ
        c = float(np.dot(a, z))
        if np.linalg.norm(v) < 1e-9:
            self.q = np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0.0, 1, 0, 0])
        else:
            q = np.array([1.0 + c, *v])
            self.q = q / np.linalg.norm(q)
        self.bias[:] = 0.0
        self.initialized = True

    def update(self, gyro, acc, dt):
        """gyro (rad/s), acc (m/s², 比力) は胴体座標。重力の向き (胴体座標の単位ベクトル) を返す。"""
        g = np.asarray(gyro, dtype=np.float64)
        a = np.asarray(acc, dtype=np.float64)
        if not self.initialized:
            self.reset_from_acc(a)
        an = np.linalg.norm(a)
        e = np.zeros(3)
        if self.win[0] * 9.81 < an < self.win[1] * 9.81:
            up_meas = a / an
            up_est = -self.gravity()
            e = np.cross(up_meas, up_est)  # 推定を測定へ回す向きの誤差
            if self.ki > 0:
                self.bias -= self.ki * e * dt
        w = g - self.bias + self.kp * e
        dq = 0.5 * _quat_mul(self.q, np.array([0.0, *w])) * dt
        self.q = self.q + dq
        self.q /= np.linalg.norm(self.q)
        return self.gravity()

    def gravity(self):
        return _rotate_world_to_body(self.q, np.array([0.0, 0.0, -1.0]))

    def tilt(self):
        """鉛直からの傾き (rad)。"""
        return float(np.arccos(np.clip(-self.gravity()[2], -1.0, 1.0)))
