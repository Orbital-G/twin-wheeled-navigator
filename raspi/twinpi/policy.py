"""方策 (MLP) を numpy だけで動かす。Pi 4 に torch は入れない。

ファイルは learning/tools/export_policy.py が作る learning/results/<exp>/policy.npz。
"""
from __future__ import annotations

import json
import pathlib

import numpy as np


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


_ACT = {"elu": _elu, "relu": lambda x: np.maximum(x, 0), "tanh": np.tanh}


class NumpyPolicy:
    def __init__(self, path):
        path = pathlib.Path(path)
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.mean = z["norm_mean"].astype(np.float64)
        self.den = z["norm_std"].astype(np.float64) + self.meta["norm_eps"]
        n = self.meta["n_layers"]
        self.W = [z[f"w{i}"].astype(np.float64) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(n)]
        self.act = _ACT[self.meta["activation"]]
        self.num_obs = self.meta["num_obs"]
        self.num_actions = self.meta["num_actions"]
        self.path = path

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """obs (num_obs,) → 行動 (num_actions,)。クリップはしない (呼ぶ側で [-1, 1] に)。"""
        x = (np.asarray(obs, dtype=np.float64) - self.mean) / self.den
        for i in range(len(self.W) - 1):
            x = self.act(self.W[i] @ x + self.b[i])
        return self.W[-1] @ x + self.b[-1]
