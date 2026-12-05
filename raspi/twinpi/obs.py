"""観測ベクトルを作る。learning/twr/env.py の get_observations と同じ並び・スケール (ノイズは足さない)。

並びとスケールは policy.npz の meta から読むので, 学習側で変えてもここは直さなくてよい
(新しい種類の観測を足した時だけ SOURCES に足す)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RobotState:
    """方策に渡す前の物理量。座標は胴体 (x 前, y 左, z 上), 関節は学習のモデルと同じ向きと原点。"""
    ang_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))     # rad/s
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]))  # 単位ベクトル
    hip_pos: np.ndarray = field(default_factory=lambda: np.zeros(2))     # [R, L] rad
    hip_vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    wheel_vel: np.ndarray = field(default_factory=lambda: np.zeros(2))


class ObsBuilder:
    SOURCES = {
        "ang_vel": lambda st, cmd, last: st.ang_vel,
        "gravity": lambda st, cmd, last: st.gravity,
        "commands": lambda st, cmd, last: cmd,          # 指令 - offset (呼ぶ側で引いておく)
        "hip_pos": lambda st, cmd, last: st.hip_pos,
        "hip_vel": lambda st, cmd, last: st.hip_vel,
        "wheel_vel": lambda st, cmd, last: st.wheel_vel,
        "last_actions": lambda st, cmd, last: last,
    }

    def __init__(self, meta: dict):
        self.layout = [(n, int(k)) for n, k in meta["obs_layout"]]
        missing = [n for n, _ in self.layout if n not in self.SOURCES]
        if missing:
            raise ValueError(f"この観測は Pi 側にまだ無い: {missing} (twinpi/obs.py の SOURCES に足す)")
        self.scales = {n: np.asarray(meta["obs_scales"][n], dtype=np.float64) for n, _ in self.layout}
        self.size = sum(k for _, k in self.layout)
        assert self.size == meta["num_obs"]

    def __call__(self, st: RobotState, command: np.ndarray, last_action: np.ndarray) -> np.ndarray:
        parts = []
        for n, k in self.layout:
            v = np.asarray(self.SOURCES[n](st, command, last_action), dtype=np.float64).reshape(-1)
            assert v.shape[0] == k, (n, v.shape)
            parts.append(v * self.scales[n])
        return np.concatenate(parts)
