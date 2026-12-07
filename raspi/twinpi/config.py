"""設定 (raspi/config.yaml) と方策 (learning/results/<exp>/policy.npz) の読み込み, キャリブレーションの値の保存。"""
from __future__ import annotations

import math
import pathlib

import numpy as np
import yaml

RASPI = pathlib.Path(__file__).resolve().parents[1]
ROOT = RASPI.parent
DEFAULT_CONFIG = RASPI / "config.yaml"
SIDES = ("R", "L")  # 方策の並び [R, L] と同じ


def load_config(path=None) -> dict:
    return yaml.safe_load(pathlib.Path(path or DEFAULT_CONFIG).read_text())


def policy_path(cfg) -> pathlib.Path:
    return ROOT / "learning" / "results" / cfg["policy"]["exp"] / "policy.npz"


# ---------------------------------------------------------------- 股関節の原点
def wrap2pi(x):
    return x % (2 * math.pi)


# sensor_gear = センサの回転 / 関節の回転。股関節は v0.14 からセンサ (AS5048) が減速機の出力側にあるので 1
# (v0.10 まではモータ軸で 5。その時はモータが 1 回転しても関節は 2π/5 しか回らず, 何回転目かを窓で決めていた)

def hip_zero_from_ref(raw_at_ref, sign, sensor_gear, q_ref):
    """関節が q_ref の時のセンサの値 raw_at_ref から, 関節 0 rad の時のセンサの値 (zero) を出す。
    ファーム: φ = sign*(raw - zero), 関節角 = φ/sensor_gear + k*2π/sensor_gear (窓に入る k)。"""
    return wrap2pi(raw_at_ref - sign * sensor_gear * q_ref)


def hip_window_lo(hip_range, sensor_gear):
    """起動した時に関節角を一つに決める窓 [lo, lo + 2π/sensor_gear) の下の端。可動域を真ん中に置く。"""
    lo, hi = hip_range
    width = 2 * math.pi / sensor_gear
    spare = width - (hi - lo)
    if spare <= 0:
        raise ValueError(f"可動域 {hi - lo:.3f} rad が 2π/sensor_gear = {width:.3f} rad より広い: "
                         "センサの値から関節角が決まらない (センサを出力側に付けると 2π まで使える)")
    return lo - spare / 2


def joint_from_raw(raw, zero, sign, sensor_gear, win_lo):
    """センサの値 (0〜2π) から関節角を一つ選ぶ (ファームと同じ計算, テストと道具用)。"""
    width = 2 * math.pi / sensor_gear
    q = (sign * (raw - zero)) / sensor_gear
    return win_lo + ((q - win_lo) % width)


def calib_path(cfg) -> pathlib.Path:
    return pathlib.Path(cfg["calibration"]["file"]).expanduser()


def load_calib(cfg):
    p = calib_path(cfg)
    if not p.exists():
        return None
    d = yaml.safe_load(p.read_text()) or {}
    if not all(s in d.get("hip_zero", {}) for s in SIDES):
        return None
    return d


def save_calib(cfg, hip_zero: dict, hip_ref: dict, note=""):
    import datetime
    p = calib_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = {"hip_zero": {s: float(hip_zero[s]) for s in SIDES},
         "hip_ref": {s: float(hip_ref[s]) for s in SIDES},
         "sensor_gear": float(cfg["mks"]["hip"]["sensor_gear"]),
         "date": datetime.datetime.now().isoformat(timespec="seconds"), "note": note}
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    return d


def imu_rotation(cfg) -> np.ndarray:
    R = np.asarray(cfg["imu"]["R_body_imu"], dtype=np.float64)
    if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or abs(np.linalg.det(R) - 1) > 1e-6:
        raise ValueError("imu.R_body_imu は回転行列 (直交, 行列式 +1) にする")
    return R
