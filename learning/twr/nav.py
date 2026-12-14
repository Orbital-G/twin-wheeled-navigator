"""上位の方策の環境: AprilTag の付いたハードルへ向かい, 着く時にしゃがんでくぐる (task hurdle)。

二段構え:
  下位 (固定): 学習済みの drive の方策 (results/<low>/policy.pt)。100 Hz で 速さ・旋回・車高 の指令に従って倒立したまま走る
  上位 (学習): 10 Hz (カメラの速さ) で 下位への指令 [vx, wz, 車高] を出す
上位の観測 (Pi で作れるものだけ):
  目標のハードルの中心の位置と向き (ロボットから見た x, y と, バーの向きとのずれ)。
    Pi はタグの位置からハードルの中心を計算し (タグの番号でどの柱か, バーの高さが分かる),
    見えない間は車輪とジャイロのオドメトリで推定を進める。ここでは 見えた時は測定の誤差, 見えない間は進んだ距離に比例してずれが育つ形で真似る
  タグを最後に見てからの時間, 一度でも見たか, バーの高さ (立ち姿勢の頭の高さとの差), 残りのハードルが最後か
  胴体の前後の速さ (車輪から), 旋回の角速度, 車高 (脚の角度から), 重力の向き, 前回の行動
ハードルに当たったか: ロボットの頭 (胴体のメッシュの上の面) と横幅 (車輪の外側) の点が, バーの通る面を越える時に
  バーより上, または柱より外にあれば当たり (バーと柱は物理では置かない。当たったら終わり)
コースは置いた時のロボットの位置と向きから作る (向きは ±heading_deg ずらす)。ハードルは n 本, 1 本ずつ目標にする
"""
from __future__ import annotations

import math

import numpy as np
import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import transform_by_quat

from .common import RESULTS, load_yaml
from .env import TwrEnv, _rand
from .robot import ROOT


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def robot_points(model_path):
    """胴体の座標で, ハードルとの当たりを調べる点: 頭 (胴体のメッシュの上の面) と横幅 (全部の部品の y の外側)。
    立ち姿勢 (q=0) の値。脚は胴体に付いたまま動くと見なす (横幅にだけ使うので十分)。"""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(model_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = m.body("base").id
    Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
    top, side = [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mi = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        loc = (w - pb) @ Rb                      # 胴体の座標
        if m.geom_bodyid[g] == b:
            top.append(loc)
        side.append(loc)
    top, side = np.concatenate(top), np.concatenate(side)

    def grid_max(p, key, cell=0.01):
        """(x, y) の 1 cm の升ごとに key (z または |y|) が一番大きい点だけ残す。"""
        ij = np.round(p[:, :2] / cell).astype(int)
        best = {}
        for k, (i, j) in enumerate(map(tuple, ij)):
            if (i, j) not in best or key[k] > key[best[(i, j)]]:
                best[(i, j)] = k
        return p[list(best.values())]

    top = grid_max(top[top[:, 2] > top[:, 2].max() - 0.04], top[top[:, 2] > top[:, 2].max() - 0.04][:, 2])
    ay = np.abs(side[:, 1])
    side = side[ay > ay.max() - 0.01]
    return np.concatenate([top, side]).astype(np.float32), float(top[:, 2].max()), float(ay.max())


class NavEnv:
    def __init__(self, num_envs, cfgs, show_viewer=False, camera=False):
        self.cfgs = cfgs
        self.cfg = cfgs
        nc = self.nc = cfgs["nav"]
        low_dir = RESULTS / nc["low_level"]
        lc = load_yaml(low_dir / "cfgs.yaml")
        # 下位の環境: 指令はこちらで毎周期書き込む (自分では引き直さない), ジャンプの合図は出さない, 終わりはこちらで決める
        lc["command"]["resampling_time_s"] = 1e9
        if lc["command"].get("jump"):
            lc["command"]["jump"]["interval_s"] = 1e12
        lc["env"]["episode_length_s"] = 1e6
        if nc.get("push_interval_s") and lc.get("domain_rand", {}).get("enabled"):
            lc["domain_rand"]["push_interval_s"] = nc["push_interval_s"]
        cfgs["low_cfgs"] = lc
        self.low = TwrEnv(num_envs, lc, show_viewer=show_viewer, camera=camera)
        self.low_policy = torch.jit.load(str(low_dir / "policy.pt"), map_location=str(gs.device)).eval()
        L = self.low
        self.num_envs, self.device = num_envs, gs.device
        self.num_actions = 3
        self.dec = int(nc["decimation"])
        self.dt = L.dt * self.dec
        self.max_episode_length = math.ceil(nc["episode_length_s"] / self.dt)
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=gs.tc_float, device=gs.device)
        self.h_lo, self.h_hi = L.cc["height"]["range"]
        self.h_nom = L.base_z0
        pts, top_z, half_w = robot_points(ROOT / lc["env"]["model"])
        self.pts = t(pts)
        self.top_nom = self.h_nom + top_z     # 立ち姿勢の頭の高さ (床から)
        self.half_w = half_w
        cam = nc["camera"]
        self.cam_pos = t(cam["pos"])           # 胴体の座標
        self.hfov, self.vfov = math.radians(cam["hfov_deg"]) / 2, math.radians(cam["vfov_deg"]) / 2
        self.nb = int(nc["course"]["n"])
        self._alloc()
        self.reward_scales = {k: v * self.dt for k, v in nc["reward"]["scales"].items()}
        self.episode_sums = {k: torch.zeros(num_envs, dtype=gs.tc_float, device=gs.device) for k in self.reward_scales}
        self.reset()

    # ------------------------------------------------------------------ state
    def _alloc(self):
        n, nb = self.num_envs, self.nb
        z = lambda *s: torch.zeros((n, *s), dtype=gs.tc_float, device=gs.device)
        self.bar_xy, self.bar_yaw = z(nb, 2), z(nb)      # バーの中心 (世界), コースの向き
        self.bar_h, self.bar_w = z(nb), z(nb)              # バーの下の端の高さ, 柱の間隔
        self.tag_side, self.tag_z = z(nb), z(nb)           # タグの柱 (+1 左 / -1 右), 高さ
        self.target = torch.zeros(n, dtype=torch.long, device=gs.device)
        self.est_err = z(3)                                # 推定のずれ (dx, dy, dyaw, ロボットから見た)
        self.age, self.seen = z(), z()
        self.detected = z()
        self.actions, self.last_actions = z(3), z(3)
        self.cmd = z(3)
        self.prev_s = z()                                  # 目標のバーまでのコースに沿った距離 (前の周期)
        self.prev_rel = z(nb, 2)                           # 全部のバーの, コースの座標でのロボットの位置 (前の周期)
        self.episode_length_buf = torch.zeros(n, dtype=gs.tc_int, device=gs.device)
        self.rew_buf = z()
        self.reset_buf = torch.ones(n, dtype=torch.bool, device=gs.device)
        self.extras = {"log": {}}
        self.stats = {"ep": 0, "success": 0, "hit": 0, "fall": 0, "timeout": 0, "bars": 0}
        self.ev = {k: torch.zeros(n, dtype=torch.bool, device=gs.device) for k in ("cross", "hit", "fall", "done")}

    def _course(self, mask):
        """置いた時の位置と向きからコースを作る。"""
        c, n, nb = self.nc["course"], self.num_envs, self.nb
        L = self.low
        p0 = L.base_pos[:, :2]
        fwd = transform_by_quat(torch.tensor([1.0, 0, 0], device=gs.device).expand(n, -1), L.base_quat)
        yaw0 = torch.atan2(fwd[:, 1], fwd[:, 0])
        th = yaw0 + _rand(-1, 1, (n,)) * math.radians(c["heading_deg"])
        d = torch.stack([torch.cos(th), torch.sin(th)], -1)
        nrm = torch.stack([-d[:, 1], d[:, 0]], -1)
        org = p0 + nrm * _rand(-c["lateral"], c["lateral"], (n, 1))
        s = _rand(*c["first"], (n,))
        xy, hh, ww = [], [], []
        for k in range(nb):
            xy.append(org + d * s.unsqueeze(-1))
            s = s + _rand(*c["gap"], (n,))
            hh.append(_rand(*c["bar_h"], (n,)))
            ww.append(_rand(*c["width"], (n,)))
        xy, hh, ww = torch.stack(xy, 1), torch.stack(hh, 1), torch.stack(ww, 1)
        m1, m2 = mask.view(-1, 1), mask.view(-1, 1, 1)
        self.bar_xy = torch.where(m2, xy, self.bar_xy)
        self.bar_yaw = torch.where(m1, th.unsqueeze(-1).expand(-1, nb), self.bar_yaw)
        self.bar_h = torch.where(m1, hh, self.bar_h)
        self.bar_w = torch.where(m1, ww, self.bar_w)
        side = torch.where(torch.rand((n, nb), device=gs.device) < 0.5, 1.0, -1.0)
        self.tag_side = torch.where(m1, side, self.tag_side)
        self.tag_z = torch.where(m1, _rand(*self.nc["camera"]["tag_z"], (n, nb)), self.tag_z)
        self.target.masked_fill_(mask, 0)
        self.est_err.masked_fill_(mask.unsqueeze(-1), 0.0)
        self.age.masked_fill_(mask, 10.0)
        self.seen.masked_fill_(mask, 0.0)
        rel = self._rel_all()
        self.prev_rel = torch.where(m2, rel, self.prev_rel)
        self.prev_s = torch.where(mask, -self._tgt(rel)[:, 0], self.prev_s)

    def _rel_all(self, pts=None):
        """ロボットの位置 (または pts: (n, k, 2)) を各バーのコースの座標 (バーの中心が原点, x がコースの向き) で。"""
        p = self.low.base_pos[:, None, :2] if pts is None else pts
        c, s = torch.cos(self.bar_yaw), torch.sin(self.bar_yaw)            # (n, nb)
        dx = p[:, None, :, 0] - self.bar_xy[:, :, None, 0]                  # (n, nb, k)
        dy = p[:, None, :, 1] - self.bar_xy[:, :, None, 1]
        x = c[..., None] * dx + s[..., None] * dy
        y = -s[..., None] * dx + c[..., None] * dy
        out = torch.stack([x, y], -1)
        return out[:, :, 0] if pts is None else out

    def _tgt(self, rel):
        i = self.target.clamp(max=self.nb - 1)
        return rel[torch.arange(self.num_envs, device=gs.device), i]

    def _robot_yaw(self):
        L = self.low
        fwd = transform_by_quat(torch.tensor([1.0, 0, 0], device=gs.device).expand(self.num_envs, -1), L.base_quat)
        return torch.atan2(fwd[:, 1], fwd[:, 0])

    # ------------------------------------------------------------------ step
    def step(self, actions):
        n, L, nc = self.num_envs, self.low, self.nc
        self.actions = torch.clip(actions, -1.0, 1.0)
        a = self.actions
        ac = nc["action"]
        cmd = torch.stack([
            ac["vx"][0] + (a[:, 0] + 1) / 2 * (ac["vx"][1] - ac["vx"][0]),
            a[:, 1] * ac["wz"],
            self.h_lo + (a[:, 2] + 1) / 2 * (self.h_hi - self.h_lo),
        ], -1)
        self.cmd = cmd
        for v in self.ev.values():
            v.zero_()
        hc = L.cmd_names.index("height")
        for _ in range(self.dec):
            live = ~self.ev["done"]
            L.commands[:, 0], L.commands[:, 1], L.commands[:, hc] = cmd[:, 0], cmd[:, 1], cmd[:, 2]
            with torch.inference_mode():
                act = self.low_policy(L.get_observations()["policy"])
            _, _, low_reset, _ = L.step(act.clone())
            fell = low_reset & live
            self.ev["fall"] |= fell
            self.ev["done"] |= fell
            if not fell.all():
                self._check_bars(live & ~fell)
        self.episode_length_buf += 1
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~self.ev["done"]
        success = self.target >= self.nb
        self._update_estimate()

        self.rew_buf.zero_()
        for name, s in self.reward_scales.items():
            r = getattr(self, "_reward_" + name)() * s
            self.rew_buf += r
            self.episode_sums[name] += r
        done = self.ev["done"] | timeout | success
        self.reset_buf = done
        self.extras["time_outs"] = timeout.to(gs.tc_float)
        st = self.stats
        k = int(done.sum())
        if k:
            st["ep"] += k
            st["success"] += int(success.sum())
            st["hit"] += int(self.ev["hit"].sum())
            st["fall"] += int((self.ev["fall"] & ~self.ev["hit"]).sum())
            st["timeout"] += int(timeout.sum())
            st["bars"] += int(self.target[done].clamp(max=self.nb).sum())
        if st["ep"]:
            e = st["ep"]
            self.extras["log"] = {"/nav/success": st["success"] / e, "/nav/hit": st["hit"] / e,
                                  "/nav/fall": st["fall"] / e, "/nav/timeout": st["timeout"] / e,
                                  "/nav/bars_per_ep": st["bars"] / e}
        self._reset_idx(done)
        self.last_actions = self.actions.clone()
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    def _check_bars(self, live):
        """バーの面を越えた点を調べる。目標のバーを越えたら次へ。"""
        L, n = self.low, self.num_envs
        rel = self._rel_all()                                   # (n, nb, 2)
        i = self.target.clamp(max=self.nb - 1)
        ar = torch.arange(n, device=gs.device)
        # ロボットの点 (世界) → 目標のバーの座標
        pw = transform_by_quat(self.pts.unsqueeze(0).expand(n, -1, -1), L.base_quat.unsqueeze(1).expand(-1, len(self.pts), -1)) \
            + L.base_pos.unsqueeze(1)
        pr = self._rel_all(pw[..., :2])[ar, i]                  # (n, k, 2)
        r = self.nc["course"]["bar_radius"]
        slab = pr[..., 0].abs() < r
        over = pw[..., 2] > self.bar_h[ar, i].unsqueeze(-1)
        out = pr[..., 1].abs() > (self.bar_w[ar, i] / 2).unsqueeze(-1)
        hit = (slab & (over | out)).any(-1) & live & (self.target < self.nb)
        self.ev["hit"] |= hit
        self.ev["done"] |= hit
        # 胴体の中心がバーの面を越えた (向こう側へ 5 cm)
        crossed = (rel[ar, i, 0] > 0.05) & live & ~hit & (self.target < self.nb)
        self.ev["cross"] |= crossed
        self.target = self.target + crossed.long()
        # 次のバーへ移ったら, 推定は見るまで無い (タグの番号が変わる)
        self.age = torch.where(crossed, torch.full_like(self.age, 10.0), self.age)
        self.seen = torch.where(crossed, torch.zeros_like(self.seen), self.seen)

    # ------------------------------------------------------------------ camera and estimate
    def _tag_world(self):
        i = self.target.clamp(max=self.nb - 1)
        ar = torch.arange(self.num_envs, device=gs.device)
        th = self.bar_yaw[ar, i]
        nrm = torch.stack([-torch.sin(th), torch.cos(th)], -1)
        off = self.nc["camera"]["tag_offset"]
        xy = self.bar_xy[ar, i] + nrm * ((self.bar_w[ar, i] / 2 + off) * self.tag_side[ar, i]).unsqueeze(-1)
        return torch.cat([xy, self.tag_z[ar, i].unsqueeze(-1)], -1), th

    def _update_estimate(self):
        """タグが見えたら推定を測り直す。見えない間は進んだ距離に比例してずれが育つ (オドメトリ)。"""
        L, n, cam = self.low, self.num_envs, self.nc["camera"]
        tag, th = self._tag_world()
        cp = transform_by_quat(self.cam_pos.expand(n, -1), L.base_quat) + L.base_pos
        v = transform_by_quat(tag - cp, torch.stack([L.base_quat[:, 0], -L.base_quat[:, 1], -L.base_quat[:, 2],
                                                     -L.base_quat[:, 3]], -1))   # カメラ (胴体) の座標
        dist = v.norm(dim=-1)
        az = torch.atan2(v[:, 1], v[:, 0])
        el = torch.atan2(v[:, 2], v[:, 0])
        # タグの面の向き (コースの向きの逆) と視線のなす角
        yaw = self._robot_yaw()
        look = torch.atan2(tag[:, 1] - cp[:, 1], tag[:, 0] - cp[:, 0])
        incid = _wrap(look - th).abs()
        vis = (v[:, 0] > 0) & (az.abs() < self.hfov) & (el.abs() < self.vfov) & (dist > cam["range"][0]) & \
              (dist < cam["range"][1]) & (incid < math.radians(cam["max_incidence_deg"])) & (self.target < self.nb)
        vis &= torch.rand(n, device=gs.device) > cam["drop_prob"]
        self.detected = vis.to(gs.tc_float)
        # 測った時のずれ: 距離に比例 + 一定
        e_meas = torch.randn((n, 3), device=gs.device) * torch.stack([
            cam["noise_rel"] * dist + cam["noise_abs"], cam["noise_rel"] * dist + cam["noise_abs"],
            torch.full_like(dist, math.radians(cam["noise_yaw_deg"]))], -1)
        # オドメトリのずれ: この周期に進んだ距離と回った角度に比例
        step = (L.base_lin_vel[:, 0].abs() * self.dt).unsqueeze(-1)
        turn = (L.base_ang_vel[:, 2].abs() * self.dt).unsqueeze(-1)
        od = self.nc["odometry"]
        drift = torch.randn((n, 3), device=gs.device) * (step * torch.tensor([od["pos"], od["pos"], od["yaw"]], device=gs.device)
                                                          + turn * torch.tensor([0, 0, od["yaw_per_rad"]], device=gs.device))
        self.est_err = torch.where(vis.unsqueeze(-1), e_meas, self.est_err + drift)
        self.age = torch.where(vis, torch.zeros_like(self.age), (self.age + self.dt).clamp(max=10.0))
        self.seen = torch.where(vis, torch.ones_like(self.seen), self.seen)

    # ------------------------------------------------------------------ obs
    def target_in_robot(self):
        """目標のバーの中心 (ロボットの向きの座標の x, y) と, バーの向きとロボットの向きのずれ。真の値。"""
        L, n = self.low, self.num_envs
        i = self.target.clamp(max=self.nb - 1)
        ar = torch.arange(n, device=gs.device)
        yaw = self._robot_yaw()
        d = self.bar_xy[ar, i] - L.base_pos[:, :2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        x, y = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        return torch.stack([x, y, _wrap(self.bar_yaw[ar, i] - yaw)], -1)

    def get_observations(self):
        L, n, nc = self.low, self.num_envs, self.nc
        i = self.target.clamp(max=self.nb - 1)
        ar = torch.arange(n, device=gs.device)
        true = self.target_in_robot()
        est = (true + self.est_err) * self.seen.unsqueeze(-1)
        nz = nc["noise"]
        u = lambda x, w: x + (torch.rand_like(x) * 2 - 1) * w
        last = (self.target >= self.nb - 1).to(gs.tc_float)
        bar_rel = (self.bar_h[ar, i] - self.top_nom) * 10.0
        policy = torch.cat([
            est[:, :2].clamp(-3, 3), est[:, 2:3],
            (self.age / 2.0).clamp(max=1.0).unsqueeze(-1), self.seen.unsqueeze(-1), self.detected.unsqueeze(-1),
            bar_rel.unsqueeze(-1), last.unsqueeze(-1),
            u(L.base_lin_vel[:, :1], nz["vx"]) * 2.0, u(L.base_ang_vel[:, 2:3], nz["wz"]) * 0.5,
            (u(L.ride_h, nz["height"]) - self.h_nom).unsqueeze(-1) * 10.0,
            u(L.projected_gravity[:, :2], 0.03),
            self.last_actions,
        ], -1)
        priv = torch.cat([true[:, :2].clamp(-3, 3), true[:, 2:3], (self.bar_w[ar, i] - 0.4).unsqueeze(-1) * 10.0,
                          L.base_lin_vel * 2.0, L.dr_obs], -1)
        return TensorDict({"policy": policy, "privileged": priv}, batch_size=[n])

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, mask):
        if not mask.any():
            return
        L = self.low
        L._reset_idx(mask)
        L._update_state()
        self._course(mask)
        self.episode_length_buf.masked_fill_(mask, 0)
        self.actions.masked_fill_(mask.unsqueeze(-1), 0.0)
        self.last_actions.masked_fill_(mask.unsqueeze(-1), 0.0)
        cnt = mask.sum().clamp(min=1)
        self.extras["episode"] = {f"rew_{k}": (v * mask).sum() / cnt for k, v in self.episode_sums.items()}
        for v in self.episode_sums.values():
            v.masked_fill_(mask, 0.0)

    def reset(self):
        m = torch.ones(self.num_envs, dtype=torch.bool, device=gs.device)
        self.low._reset_idx(m)
        self.low._update_state()
        self._course(m)
        self._update_estimate()
        return self.get_observations()

    # ------------------------------------------------------------------ rewards (重みは 1 秒あたり)
    def _reward_progress(self):
        """目標のバーへコースに沿って近づいた速さ (m/s)。越えた周期はそのバーの向こう側への分も数える。"""
        rel = self._rel_all()
        n = self.num_envs
        ar = torch.arange(n, device=gs.device)
        prev_i = (self.target - self.ev["cross"].long()).clamp(max=self.nb - 1)
        s_now = rel[ar, prev_i, 0]
        s_prev = self.prev_rel[ar, prev_i, 0]
        self.prev_rel = rel
        v = (s_now - s_prev) / self.dt
        return v.clamp(-1.0, 1.0) * ~(self.ev["hit"] | self.ev["fall"])

    def _reward_cross(self):
        return self.ev["cross"].to(gs.tc_float) / self.dt

    def _reward_hit(self):
        return self.ev["hit"].to(gs.tc_float) / self.dt

    def _reward_fall(self):
        return (self.ev["fall"] & ~self.ev["hit"]).to(gs.tc_float) / self.dt

    def _reward_crouch(self):
        """立ち姿勢より低い車高 (m)。くぐる時だけしゃがむように。"""
        return (self.h_nom - self.low.ride_h).clamp(min=0) * 10.0

    def _reward_lateral(self):
        """目標のバーの中心からの横のずれ (m)。"""
        rel = self._rel_all()
        return self._tgt(rel)[:, 1].abs() * (self.target < self.nb)

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.actions - self.last_actions), dim=-1)

    def _reward_success(self):
        return (self.target >= self.nb).to(gs.tc_float) / self.dt
