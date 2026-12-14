"""学習用の地形 (heightfield)。タスク terrain で使う。

段差は車輪で乗り上げられない (車輪の半径 4 cm, トルク 0.15 N·m では数 mm まで)。上がるのは坂かジャンプ。
区画 (tile) ごとに次のどれかを置く:
  flat     平ら
  curb     細長い段 (縁石)。両端は坂。片輪だけ乗って走る
  platform 台。辺ごとに坂か切り立った段 (降りる / 跳び乗る)
  bumps    低い凸凹
  ridge    なだらかな山 (左右に傾いた面)
  hump     坂の山: 上り → 平ら → 下り を区画の端から端まで (コースのスロープのアップダウン)。向きは x か y
heightfield の行は x, 列は y。セル (i, j) の高さは点 (x0 + i h, y0 + j h) の高さ。
"""
from __future__ import annotations

import math

import numpy as np

TYPES = ("flat", "curb", "platform", "bumps", "ridge", "hump")


# 録画用のコース (play.py)。ロボットは原点から +x 向きに走る。y = 0 が道の真ん中
COURSE = {
    "step_up": (1.5, 3.0, 0.03),       # x の範囲と高さ。両端は切り立った段 (跳び乗って, 降りる)
    "curb": (6.0, 7.6, 0.03, -0.6, -0.06),  # x の範囲, 高さ, y の範囲 (右の車輪だけが乗る)。両端は坂
    "curb_ramp_deg": 10.0,
    "length": 11.0, "width": 4.0,
}


class TerrainMap:
    def __init__(self, cfg, seed=0):
        self.c = cfg
        rng = np.random.default_rng(seed)
        self.hs = cfg["horizontal_scale"]
        if cfg.get("course"):
            self._course()
            return
        if cfg.get("lanes"):
            self._lanes(rng)
            return
        n_tile = cfg["n_tiles"]
        self.tile_cells = int(round(cfg["tile_size"] / self.hs))
        n = n_tile * self.tile_cells + 1
        self.hf = np.zeros((n, n), dtype=np.float32)
        size = (n - 1) * self.hs
        self.origin = np.array([-size / 2, -size / 2])   # ロボットは原点のまわりに置く
        w = np.zeros(len(TYPES))
        w[:len(cfg["weights"])] = cfg["weights"]   # 足りない種類は 0
        self.tile_type = np.empty((n_tile, n_tile), dtype=object)
        for a in range(n_tile):
            for b in range(n_tile):
                t = TYPES[rng.choice(len(TYPES), p=w / w.sum())]
                self.tile_type[a, b] = t
                i0, j0 = a * self.tile_cells, b * self.tile_cells
                tile = np.zeros((self.tile_cells + 1, self.tile_cells + 1), dtype=np.float32)
                getattr(self, "_" + t)(tile, rng)
                self.hf[i0:i0 + self.tile_cells + 1, j0:j0 + self.tile_cells + 1] = np.maximum(
                    self.hf[i0:i0 + self.tile_cells + 1, j0:j0 + self.tile_cells + 1], tile)
        self.hf[0, :] = self.hf[-1, :] = self.hf[:, 0] = self.hf[:, -1] = 0.0
        self._spawn_points(rng)

    def _course(self):
        C, hs = COURSE, self.hs
        nx, ny = int(C["length"] / hs) + 1, int(C["width"] / hs) + 1
        self.origin = np.array([-1.0, -C["width"] / 2])
        x = self.origin[0] + np.arange(nx) * hs
        y = self.origin[1] + np.arange(ny) * hs
        X, Y = np.meshgrid(x, y, indexing="ij")
        hf = np.zeros((nx, ny), dtype=np.float32)
        x0, x1, h = C["step_up"]
        hf[(X >= x0) & (X < x1)] = h
        x0, x1, h, y0, y1 = C["curb"]
        rl = h / math.tan(math.radians(C["curb_ramp_deg"]))
        prof = np.clip(np.minimum(X - x0, x1 - X) / rl, 0, 1) * h
        m = (Y >= y0) & (Y < y1)
        hf[m] = np.maximum(hf[m], prof[m])
        hf[0, :] = hf[-1, :] = hf[:, 0] = hf[:, -1] = 0.0
        self.hf = hf
        self.spawn_xy = np.zeros((1, 2))
        self.spawn_z = np.zeros(1)

    def _lanes(self, rng):
        """タスク hurdle のコース: +x 向きのレーンを並べる。各レーンに ハードル 2 本 (地形には置かない) → 坂の山 → ジャンプの角材。
        レーンの中の位置 (x, レーンの始まりが 0) は self.lane に入れる (nav.py が読む)。"""
        c, hs = self.c["lanes"], self.hs
        nl, lw, ll = int(c["n"]), c["width"], c["length"]
        nx, ny = int(round(ll / hs)) + 1, int(round(nl * lw / hs)) + 1
        self.origin = np.array([-0.5, -nl * lw / 2])
        x = self.origin[0] + np.arange(nx) * hs
        hf = np.zeros((nx, ny), dtype=np.float32)
        U = lambda r: float(rng.uniform(*r))
        lanes = []
        for j in range(nl):
            yc = self.origin[1] + (j + 0.5) * lw
            h1 = U(c["first"]); h2 = h1 + U(c["gap"])
            a = h2 + U(c["gap_slope"])
            hh = U(c["hump_height"])
            up = hh / math.tan(math.radians(U(c["hump_ramp_deg"])))
            dn = hh / math.tan(math.radians(U(c["hump_ramp_deg"])))
            top = U(c["hump_top"])
            b = a + up + top + dn
            jx = b + U(c["gap_jump"])
            jh, jd = U(c["jump_height"]), U(c["jump_depth"])
            prof = np.clip(np.minimum((x - a) / up, (b - x) / dn), 0, 1) * hh
            prof = np.where((x >= jx) & (x < jx + jd), jh, prof).astype(np.float32)
            j0 = int(round((yc - lw / 2 + c["edge"] - self.origin[1]) / hs))
            j1 = int(round((yc + lw / 2 - c["edge"] - self.origin[1]) / hs))
            hf[:, j0:j1] = prof[:, None]
            lanes.append(dict(y=yc, h1=h1, h2=h2, slope0=a, slope1=b, hump_h=hh, jump=jx, jump_h=jh, jump_d=jd))
        hf[0, :] = hf[-1, :] = hf[:, 0] = hf[:, -1] = 0.0
        self.hf = hf
        self.lane = {k: np.array([L[k] for L in lanes], dtype=np.float32) for k in lanes[0]}
        self.lane_width = lw
        # 置く所: レーンの始まり (x = 0) の真ん中のまわり
        k = np.arange(nl).repeat(5)
        dy = np.tile(np.linspace(-c["spawn_lateral"], c["spawn_lateral"], 5), nl)
        self.spawn_xy = np.stack([np.zeros(len(k)), self.lane["y"][k] + dy], -1)
        self.spawn_z = np.zeros(len(k))

    # ------------------------------------------------------------ 区画の形
    def _h(self, rng):
        return float(rng.uniform(*self.c["height"]))

    def _ramp_len(self, h, rng):
        return h / math.tan(math.radians(rng.uniform(*self.c["ramp_deg"])))

    def _flat(self, tile, rng):
        pass

    def _curb(self, tile, rng):
        """細長い段を 1〜2 本。向きは x か y。両端は坂。"""
        L = tile.shape[0]
        for _ in range(rng.integers(1, 3)):
            h = self._h(rng)
            wid = int(rng.uniform(*self.c["curb_width"]) / self.hs)
            c0 = rng.integers(int(0.3 / self.hs), L - wid - int(0.3 / self.hs))
            rl = self._ramp_len(h, rng) / self.hs
            s0, s1 = int(0.2 / self.hs), L - int(0.2 / self.hs)
            u = np.arange(L, dtype=np.float32)
            prof = np.clip(np.minimum(u - s0, s1 - u) / rl, 0, 1) * h   # 長さ方向: 坂 → 平ら → 坂
            band = np.zeros((L, L), dtype=np.float32)
            band[:, c0:c0 + wid] = prof[:, None]
            if rng.random() < 0.5:
                band = band.T
            np.maximum(tile, band, out=tile)

    def _platform(self, tile, rng):
        """四角い台。辺ごとに坂 (確率 ramp_prob) か切り立った段。"""
        L = tile.shape[0]
        h = self._h(rng)
        side = int(rng.uniform(*self.c["platform_size"]) / self.hs)
        i0 = rng.integers(int(0.2 / self.hs), L - side - int(0.2 / self.hs))
        j0 = rng.integers(int(0.2 / self.hs), L - side - int(0.2 / self.hs))
        u = np.arange(L, dtype=np.float32)
        g = np.full((L, L), h, dtype=np.float32)
        inside_i = (u >= i0) & (u < i0 + side)
        inside_j = (u >= j0) & (u < j0 + side)
        g[~inside_i, :] = 0
        g[:, ~inside_j] = 0
        for axis, lo, hi in ((0, i0, i0 + side), (1, j0, j0 + side)):
            for edge in (lo, hi):
                if rng.random() < self.c["ramp_prob"]:
                    rl = self._ramp_len(h, rng) / self.hs
                    d = (u - (lo - rl)) / rl if edge == lo else ((hi + rl) - u) / rl
                    m = (u < lo) if edge == lo else (u >= hi)
                    prof = np.where(m, np.clip(d, 0, 1) * h, 0).astype(np.float32)
                    other = inside_j if axis == 0 else inside_i
                    add = np.outer(prof, other) if axis == 0 else np.outer(other, prof)
                    np.maximum(g, add.astype(np.float32), out=g)
        np.maximum(tile, g, out=tile)

    def _bumps(self, tile, rng):
        L = tile.shape[0]
        for _ in range(rng.integers(6, 16)):
            h = float(rng.uniform(0.003, self.c["bump_height"]))
            a, b = (int(rng.uniform(0.08, 0.3) / self.hs) for _ in range(2))
            i, j = rng.integers(0, L - a), rng.integers(0, L - b)
            tile[i:i + a, j:j + b] = np.maximum(tile[i:i + a, j:j + b], h)

    def _ridge(self, tile, rng):
        """なだらかな山 (傾き ridge_deg まで)。片輪だけ斜面に乗ると左右に傾く。"""
        L = tile.shape[0]
        h = self._h(rng)
        rl = self._ramp_len(h, rng) / self.hs * 1.5
        u = np.arange(L, dtype=np.float32)
        c = L / 2
        prof = np.clip(1 - np.abs(u - c) / rl, 0, 1) * h
        band = np.tile(prof[:, None], (1, L)).astype(np.float32)
        band[:, :int(0.2 / self.hs)] = 0
        band[:, L - int(0.2 / self.hs):] = 0
        if rng.random() < 0.5:
            band = band.T
        np.maximum(tile, band, out=tile)

    def _hump(self, tile, rng):
        """坂の山。上りと下りの傾きは別々に引く。端から 0.2 m は平ら。"""
        L = tile.shape[0]
        h = float(rng.uniform(*self.c["hump_height"]))
        up = h / math.tan(math.radians(rng.uniform(*self.c["hump_ramp_deg"]))) / self.hs
        dn = h / math.tan(math.radians(rng.uniform(*self.c["hump_ramp_deg"]))) / self.hs
        top = rng.uniform(*self.c["hump_top"]) / self.hs
        span = up + top + dn
        lo = int(0.2 / self.hs)
        a = rng.uniform(lo, max(lo + 1, L - lo - span))
        u = np.arange(L, dtype=np.float32)
        prof = np.clip(np.minimum((u - a) / up, (a + span - u) / dn), 0, 1) * h
        band = np.tile(prof[:, None], (1, L)).astype(np.float32)
        if rng.random() < 0.5:
            band = band.T
        np.maximum(tile, band, out=tile)

    # ------------------------------------------------------------ 置く場所
    def _spawn_points(self, rng):
        """まわり spawn_radius が平らな点 (地面でも台の上でも)。"""
        r = int(self.c["spawn_radius"] / self.hs)
        hf = self.hf
        mx = _filter(hf, r, np.maximum)
        mn = _filter(hf, r, np.minimum)
        ok = (mx - mn) < 1e-4
        ok[:r + 1, :] = ok[-r - 1:, :] = ok[:, :r + 1] = ok[:, -r - 1:] = False
        m = int(self.c["spawn_margin"] / self.hs)
        ok[:m, :] = ok[-m:, :] = ok[:, :m] = ok[:, -m:] = False
        idx = np.argwhere(ok)
        sel = idx[rng.choice(len(idx), size=min(len(idx), 20000), replace=False)]
        self.spawn_xy = self.origin + sel * self.hs
        self.spawn_z = hf[sel[:, 0], sel[:, 1]]

    def pooled_max(self, r_m):
        """半径 r_m の窓の最大の高さ (車輪の下の地面の高さを見るため)。"""
        return _filter(self.hf, max(1, int(math.ceil(r_m / self.hs))), np.maximum)

    def genesis_morph(self):
        import genesis as gs
        vs = self.c["vertical_scale"]
        return gs.morphs.Terrain(height_field=np.round(self.hf / vs), horizontal_scale=self.hs, vertical_scale=vs,
                                 pos=(float(self.origin[0]), float(self.origin[1]), 0.0))


def _filter(a, r, op):
    """(2r+1)^2 の窓での max / min (端はそのまま)。"""
    out = a.copy()
    p = np.pad(a, r, mode="edge")
    n0, n1 = a.shape
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            out = op(out, p[r + di:r + di + n0, r + dj:r + dj + n1])
    return out
