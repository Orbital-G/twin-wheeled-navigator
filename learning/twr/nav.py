"""上位の方策の環境 (task hurdle): AprilTag を頼りにコースを走る。ハードル 2 本 (しゃがんでくぐる) → 坂の山 → ジャンプ。

二段構え:
  下位 (固定): 学習済みの方策 (results/<low_level>/policy.pt, 既定は坂も走れる slope)。100 Hz で 速さ・旋回・車高・ジャンプの合図 に従う
  上位 (学習): 10 Hz (カメラの速さ) で 下位への指令 [vx, wz, 車高, 跳ぶ] を出す
コース (twr/terrain.py の lanes): +x 向きのレーン。坂の山とジャンプの角材は地形として置く。ハードルは地形に置かず,
  ロボットの頭と横幅の点がバーの面を越える時に バーより上 か 柱の外 にあれば当たり (終わり)
関門 (gate) は 4 つ: [ハードル 1, ハードル 2, 坂, ジャンプ]。1 つずつ目標にし, 越えたら次へ。最後を越えたら成功
上位の観測 (Pi で作れるものだけ):
  目標の関門の位置と向き (ロボットから見た x, y と, レーンの向きとのずれ)。Pi はタグの位置から関門の位置を計算し
    (タグの番号で 何の関門か, どの柱か, バーや坂の高さ が分かる), 見えない間は車輪とジャイロのオドメトリで推定を進める。
    ここでは 見えた時は測定の誤差, 見えない間は進んだ距離に比例してずれが育つ形で真似る
  タグを最後に見てからの時間, 一度でも見たか, 今見えているか, 関門の種類, 関門の高さ
  胴体の前後の速さ (車輪から), 旋回の角速度, 車高 (脚の角度から), 重力の向き, ジャンプの合図, 前回の行動
"""
from __future__ import annotations

import math

import numpy as np
import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import inv_quat, transform_by_quat

from .common import RESULTS, load_yaml
from .env import TwrEnv, _rand
from .robot import ROOT

GATES = ("hurdle", "hurdle", "slope", "jump")
HURDLE, SLOPE, JUMP = 0, 1, 2      # 観測の種類 (one-hot の位置)
KIND = torch.tensor([HURDLE, HURDLE, SLOPE, JUMP])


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
        loc = (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - pb) @ Rb   # 胴体の座標
        if m.geom_bodyid[g] == b:
            top.append(loc)
        side.append(loc)
    top, side = np.concatenate(top), np.concatenate(side)

    def thin(p, axes, key):
        """axes の 1 cm の升ごとに key が一番大きい点だけ残す"""
        best = {}
        for k, ij in enumerate(map(tuple, np.round(p[:, axes] / 0.01).astype(int))):
            if ij not in best or key[k] > key[best[ij]]:
                best[ij] = k
        return p[list(best.values())]

    top = top[top[:, 2] > top[:, 2].max() - 0.04]
    top = thin(top, [0, 1], top[:, 2])
    ay = np.abs(side[:, 1])
    side = side[ay > ay.max() - 0.01]
    side = np.concatenate([thin(q, [0, 2], np.abs(q[:, 1])) for q in (side[side[:, 1] > 0], side[side[:, 1] < 0])])
    return np.concatenate([top, side]).astype(np.float32), float(top[:, 2].max()), float(ay.max())


class NavEnv:
    def __init__(self, num_envs, cfgs, show_viewer=False, camera=False):
        self.cfgs = cfgs
        self.cfg = cfgs
        nc = self.nc = cfgs["nav"]
        low_dir = RESULTS / nc["low_level"]
        lc = load_yaml(low_dir / "cfgs.yaml")
        # 下位の環境: 指令はこちらで毎周期書き込む (自分では引き直さない)。ジャンプの合図はこちらが出す。終わりもこちらで決める
        lc["command"]["resampling_time_s"] = 1e9
        lc["command"]["jump"]["interval_s"] = 1e12
        lc["env"]["episode_length_s"] = 1e6
        lc["env"]["spawn_yaw"] = math.radians(nc["spawn_yaw_deg"])
        if lc.get("domain_rand", {}).get("enabled"):
            lc["domain_rand"]["push_interval_s"] = nc["push_interval_s"]
        t0 = lc.get("terrain") or {"horizontal_scale": 0.02, "vertical_scale": 0.0005}
        lc["terrain"] = {"horizontal_scale": t0["horizontal_scale"], "vertical_scale": t0["vertical_scale"],
                         "lanes": nc["course"], "seed": nc["course"].get("seed", 0)}
        cfgs["low_cfgs"] = lc
        self.low = L = TwrEnv(num_envs, lc, show_viewer=show_viewer, camera=camera)
        self.low_policy = torch.jit.load(str(low_dir / "policy.pt"), map_location=str(gs.device)).eval()
        self.num_envs, self.device = num_envs, gs.device
        self.num_actions = 4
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
        self.cam_pos = t(cam["pos"])
        self.hfov, self.vfov = math.radians(cam["hfov_deg"]) / 2, math.radians(cam["vfov_deg"]) / 2
        T = L.terrain
        self.lane = {k: t(v) for k, v in T.lane.items()}
        self.lane_y0, self.lane_w = float(T.origin[1]), T.lane_width
        self.kind = KIND.to(gs.device)
        self.ng = len(GATES)
        self._alloc()
        self.reward_scales = {k: v * self.dt for k, v in nc["reward"]["scales"].items()}
        self.episode_sums = {k: torch.zeros(num_envs, dtype=gs.tc_float, device=gs.device) for k in self.reward_scales}
        self.reset()

    # ------------------------------------------------------------------ state
    def _alloc(self):
        n, G = self.num_envs, self.ng
        z = lambda *s: torch.zeros((n, *s), dtype=gs.tc_float, device=gs.device)
        self.lane_idx = torch.zeros(n, dtype=torch.long, device=gs.device)
        self.gate_x, self.cross_x, self.gate_h = z(G), z(G), z(G)   # 関門の位置 (観測の目標), 越えたとみなす x, 高さ
        self.lane_yc = z()
        self.bar_w = z(2)
        self.tag_xyz = z(G, 3)
        self.target = torch.zeros(n, dtype=torch.long, device=gs.device)
        self.est_err = z(3)
        self.age, self.seen, self.detected = z(), z(), z()
        self.actions, self.last_actions = z(4), z(4)
        self.cmd = z(3)
        self.prev_x = z()
        self.episode_length_buf = torch.zeros(n, dtype=gs.tc_int, device=gs.device)
        self.rew_buf = z()
        self.reset_buf = torch.ones(n, dtype=torch.bool, device=gs.device)
        self.extras = {"log": {}}
        self.on_low_step = None
        self.stats = {k: 0 for k in ("ep", "success", "hit", "out", "fall", "timeout", "gates", "jumps")}
        self.recent = {k: 0.0 for k in ("success", "hit", "out", "fall", "timeout", "gates", "jumps")}   # 最近の試行の平均
        self.level = 0.0 if self.nc.get("curriculum") else 1.0
        self.ev = {k: torch.zeros(n, dtype=torch.bool, device=gs.device)
                   for k in ("cross", "hit", "out", "fall", "done", "jump_cmd")}

    def _course(self, mask):
        """置いた所のレーンから関門を決める。ハードルの高さと幅, タグの柱と高さは毎回引く。"""
        L, n, c = self.low, self.num_envs, self.nc["course"]
        y = L.base_pos[:, 1]
        j = ((y - self.lane_y0) / self.lane_w - 0.5).round().long().clamp(0, len(self.lane["y"]) - 1)
        ln = {k: v[j] for k, v in self.lane.items()}
        cu, lv = self.nc.get("curriculum"), self.level
        rng = {k: [e + (h - e) * lv for e, h in zip(cu[k], c[k])] if cu else c[k] for k in ("bar_h", "bar_width")}
        bh = torch.stack([_rand(*rng["bar_h"], (n,)) for _ in range(2)], -1)
        bw = torch.stack([_rand(*rng["bar_width"], (n,)) for _ in range(2)], -1)
        gx = torch.stack([ln["h1"], ln["h2"], ln["slope0"], ln["jump"]], -1)
        cx = torch.stack([ln["h1"], ln["h2"], ln["slope1"], ln["jump"] + ln["jump_d"]], -1) + 0.05
        gh = torch.stack([bh[:, 0], bh[:, 1], ln["hump_h"], ln["jump_h"]], -1)
        side = torch.where(torch.rand((n, self.ng), device=gs.device) < 0.5, 1.0, -1.0)
        off = torch.cat([bw / 2 + c["tag_offset"], torch.full((n, 2), c["tag_side"], device=gs.device)], -1)
        tag = torch.stack([gx, ln["y"].unsqueeze(-1) + side * off, _rand(*c["tag_z"], (n, self.ng))], -1)
        m1, m2 = mask.view(-1, 1), mask.view(-1, 1, 1)
        self.lane_idx = torch.where(mask, j, self.lane_idx)
        self.lane_yc = torch.where(mask, ln["y"], self.lane_yc)
        self.gate_x = torch.where(m1, gx, self.gate_x)
        self.cross_x = torch.where(m1, cx, self.cross_x)
        self.gate_h = torch.where(m1, gh, self.gate_h)
        self.bar_w = torch.where(m1, bw, self.bar_w)
        self.tag_xyz = torch.where(m2, tag, self.tag_xyz)
        self.target.masked_fill_(mask, 0)
        self.est_err.masked_fill_(mask.unsqueeze(-1), 0.0)
        self.age.masked_fill_(mask, 10.0)
        self.seen.masked_fill_(mask, 0.0)
        self.detected.masked_fill_(mask, 0.0)
        self.prev_x = torch.where(mask, L.base_pos[:, 0], self.prev_x)

    def _sel(self, x):
        """(n, G) から目標の関門の分。"""
        return x[torch.arange(self.num_envs, device=gs.device), self.target.clamp(max=self.ng - 1)]

    def _robot_yaw(self):
        fwd = transform_by_quat(torch.tensor([1.0, 0, 0], device=gs.device).expand(self.num_envs, -1), self.low.base_quat)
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
        # ジャンプの合図 (下位の合図が終わって min_gap_s たっていれば)
        jc = L.cc["jump"]
        go = (a[:, 3] > 0) & (L.jump_elapsed > jc["window_s"] + jc["min_gap_s"])
        if go.any():
            L.jump_elapsed = torch.where(go, torch.zeros_like(L.jump_elapsed), L.jump_elapsed)
            L.jump_peak = torch.where(go, torch.zeros_like(L.jump_peak), L.jump_peak)
            L.jump_air_t = torch.where(go, torch.zeros_like(L.jump_air_t), L.jump_air_t)
            L.jump_landed &= ~go
        self.ev["jump_cmd"] = go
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
            self._check_gates(live & ~fell)
            if self.on_low_step is not None:   # 録画用 (下位の 1 周期ごと)
                self.on_low_step()
        self.episode_length_buf += 1
        success = (self.target >= self.ng) & ~self.ev["done"]
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~self.ev["done"] & ~success
        self._update_estimate()

        self.rew_buf.zero_()
        for name, s in self.reward_scales.items():
            r = getattr(self, "_reward_" + name)() * s
            self.rew_buf += r
            self.episode_sums[name] += r
        self.prev_x = L.base_pos[:, 0].clone()
        done = self.ev["done"] | timeout | success
        self.reset_buf = done
        self.extras["time_outs"] = timeout.to(gs.tc_float)
        st = self.stats
        st["jumps"] += int(go.sum())
        if done.any():
            st["ep"] += int(done.sum())
            st["success"] += int(success.sum())
            st["hit"] += int(self.ev["hit"].sum())
            st["out"] += int(self.ev["out"].sum())
            st["fall"] += int((self.ev["fall"] & ~self.ev["hit"] & ~self.ev["out"]).sum())
            st["timeout"] += int(timeout.sum())
            st["gates"] += int(self.target[done].clamp(max=self.ng).sum())
        now = {"success": success, "hit": self.ev["hit"], "out": self.ev["out"],
               "fall": self.ev["fall"] & ~self.ev["hit"] & ~self.ev["out"], "timeout": timeout,
               "gates": self.target.clamp(max=self.ng)}
        self.last_outcome = {"done": done.clone(), **{k: v.clone() for k, v in now.items()}}   # 評価用 (reset の前)
        if done.any():
            nd = int(done.sum())
            a = min(1.0, nd / 2000)
            for k, v in now.items():
                self.recent[k] += a * (float(v[done].float().mean()) - self.recent[k])
            self.recent["jumps"] = st["jumps"] / st["ep"]
            cu = self.nc.get("curriculum")
            if cu and st["ep"] > 2000:
                g = self.recent["gates"]
                if g > cu["up"]:
                    self.level = min(1.0, self.level + cu["step"] * a)
                elif g < cu["down"]:
                    self.level = max(0.0, self.level - cu["step"] * a)
        if st["ep"]:
            self.extras["log"] = {f"/nav/{k}": v for k, v in self.recent.items()}
            self.extras["log"]["/nav/level"] = self.level
        self._reset_idx(done)
        self.last_actions = self.actions.clone()
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    def _check_gates(self, live):
        """ハードルの当たり, レーンの外, 関門を越えたか。"""
        L, n = self.low, self.num_envs
        ar = torch.arange(n, device=gs.device)
        i = self.target.clamp(max=self.ng - 1)
        active = live & (self.target < self.ng)
        # ハードル: ロボットの点 (世界) がバーの面 (厚さ 2 r) の中で, バーより上か柱の外
        hurdle = active & (i < 2)
        if hurdle.any():
            k = len(self.pts)
            pw = transform_by_quat(self.pts.unsqueeze(0).expand(n, -1, -1), L.base_quat.unsqueeze(1).expand(-1, k, -1)) \
                + L.base_pos.unsqueeze(1)
            ib = i.clamp(max=1)
            slab = (pw[..., 0] - self.gate_x[ar, i].unsqueeze(-1)).abs() < self.nc["course"]["bar_radius"]
            over = pw[..., 2] > self.gate_h[ar, i].unsqueeze(-1)
            out = (pw[..., 1] - self.lane_yc.unsqueeze(-1)).abs() > (self.bar_w[ar, ib] / 2).unsqueeze(-1)
            hit = (slab & (over | out)).any(-1) & hurdle
            self.ev["hit"] |= hit
            self.ev["done"] |= hit
        # レーンの外 (隣のレーンの坂や角材に入る)
        off = ((L.base_pos[:, 1] - self.lane_yc).abs() > self.lane_w / 2 - self.nc["course"]["edge"]) & live & ~self.ev["done"]
        self.ev["out"] |= off
        self.ev["done"] |= off
        crossed = active & ~self.ev["done"] & (L.base_pos[:, 0] > self.cross_x[ar, i])
        self.ev["cross"] |= crossed
        self.target = self.target + crossed.long()
        # 次の関門へ移ったら, 推定はそのタグを見るまで無い
        self.age = torch.where(crossed, torch.full_like(self.age, 10.0), self.age)
        self.seen = torch.where(crossed, torch.zeros_like(self.seen), self.seen)

    # ------------------------------------------------------------------ camera and estimate
    def _update_estimate(self):
        """タグが見えたら推定を測り直す。見えない間は進んだ距離に比例してずれが育つ (オドメトリ)。"""
        L, n, cam = self.low, self.num_envs, self.nc["camera"]
        tag = self._sel(self.tag_xyz)
        cp = transform_by_quat(self.cam_pos.expand(n, -1), L.base_quat) + L.base_pos
        v = transform_by_quat(tag - cp, inv_quat(L.base_quat))   # 胴体 (カメラ) の座標
        dist = v.norm(dim=-1)
        az, el = torch.atan2(v[:, 1], v[:, 0]), torch.atan2(v[:, 2], v[:, 0])
        # タグの面は -x を向く (ロボットの来る方)。視線とのなす角
        look = torch.atan2(tag[:, 1] - cp[:, 1], tag[:, 0] - cp[:, 0])
        incid = look.abs()
        vis = (v[:, 0] > 0) & (az.abs() < self.hfov) & (el.abs() < self.vfov) & (dist > cam["range"][0]) & \
              (dist < cam["range"][1]) & (incid < math.radians(cam["max_incidence_deg"])) & (self.target < self.ng)
        vis &= torch.rand(n, device=gs.device) > cam["drop_prob"]
        self.detected = vis.to(gs.tc_float)
        e_meas = torch.randn((n, 3), device=gs.device) * torch.stack([
            cam["noise_rel"] * dist + cam["noise_abs"], cam["noise_rel"] * dist + cam["noise_abs"],
            torch.full_like(dist, math.radians(cam["noise_yaw_deg"]))], -1)
        od = self.nc["odometry"]
        step = (L.base_lin_vel[:, 0].abs() * self.dt).unsqueeze(-1)
        turn = (L.base_ang_vel[:, 2].abs() * self.dt).unsqueeze(-1)
        k_step = torch.tensor([od["pos"], od["pos"], od["yaw"]], device=gs.device)
        k_turn = torch.tensor([0.0, 0.0, od["yaw_per_rad"]], device=gs.device)
        drift = torch.randn((n, 3), device=gs.device) * (step * k_step + turn * k_turn)
        self.est_err = torch.where(vis.unsqueeze(-1), e_meas, self.est_err + drift)
        self.age = torch.where(vis, torch.zeros_like(self.age), (self.age + self.dt).clamp(max=10.0))
        self.seen = torch.where(vis, torch.ones_like(self.seen), self.seen)

    # ------------------------------------------------------------------ obs
    def target_in_robot(self):
        """目標の関門 (レーンの真ん中) の, ロボットの向きの座標の x, y と, レーンの向き (+x) とロボットの向きのずれ。"""
        L = self.low
        yaw = self._robot_yaw()
        dx = self._sel(self.gate_x) - L.base_pos[:, 0]
        dy = self.lane_yc - L.base_pos[:, 1]
        c, s = torch.cos(yaw), torch.sin(yaw)
        return torch.stack([c * dx + s * dy, -s * dx + c * dy, _wrap(-yaw)], -1)

    def gate_obs(self):
        i = self.target.clamp(max=self.ng - 1)
        kind = torch.nn.functional.one_hot(self.kind[i], 3).to(gs.tc_float)
        h = self._sel(self.gate_h)
        hv = torch.where(i < 2, (h - self.top_nom) * 10.0, h * 20.0)   # ハードル: 頭との差, 坂と角材: 高さ
        return kind, hv.unsqueeze(-1)

    def get_observations(self):
        L, n, nz = self.low, self.num_envs, self.nc["noise"]
        true = self.target_in_robot()
        est = (true + self.est_err) * self.seen.unsqueeze(-1)
        u = lambda x, w: x + (torch.rand_like(x) * 2 - 1) * w
        kind, hv = self.gate_obs()
        jump_sig = L.commands[:, L.cmd_names.index("jump"):L.cmd_names.index("jump") + 1]
        policy = torch.cat([
            est[:, :2].clamp(-4, 4), est[:, 2:3],
            (self.age / 2.0).clamp(max=1.0).unsqueeze(-1), self.seen.unsqueeze(-1), self.detected.unsqueeze(-1),
            kind, hv,
            u(L.base_lin_vel[:, :1], nz["vx"]) * 2.0, u(L.base_ang_vel[:, 2:3], nz["wz"]) * 0.5,
            (u(L.ride_h, nz["height"]) - self.h_nom).unsqueeze(-1) * 10.0,
            u(L.projected_gravity[:, :2], 0.03),
            jump_sig, self.last_actions,
        ], -1)
        ib = self.target.clamp(max=1)
        ar = torch.arange(n, device=gs.device)
        gnd = ((L.wheel_ground - L.wheel_pos[:, :, 2] + L.info.wheel_radius) * 20.0).clamp(-2, 2)
        priv = torch.cat([true[:, :2].clamp(-4, 4), true[:, 2:3], (self.bar_w[ar, ib] - 0.4).unsqueeze(-1) * 10.0,
                          L.base_lin_vel * 2.0, L.dr_obs, gnd], -1)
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
        self.extras["episode"].update(self.extras.get("log", {}))   # rsl_rl は episode があると log を読まない
        for v in self.episode_sums.values():
            v.masked_fill_(mask, 0.0)

    def reset(self):
        m = torch.ones(self.num_envs, dtype=torch.bool, device=gs.device)
        self.low._reset_idx(m)
        self.low._update_state()
        self._course(m)
        self.episode_length_buf.zero_()   # 学習の init_at_random_ep_len の残りで評価が早く時間切れにならないように
        self.actions.zero_()
        self.last_actions.zero_()
        self._update_estimate()
        return self.get_observations()

    # ------------------------------------------------------------------ rewards (重みは 1 秒あたり。出来事は 1/dt で 1 回分)
    def _reward_progress(self):
        """レーンに沿って (+x) 進んだ速さ m/s。"""
        v = (self.low.base_pos[:, 0] - self.prev_x) / self.dt
        bad = self.ev["hit"] | self.ev["fall"] | self.ev["out"]
        return v.clamp(-1.0, 1.0) * ~bad

    def _reward_cross(self):
        return self.ev["cross"].to(gs.tc_float) / self.dt

    def _reward_success(self):
        return ((self.target >= self.ng) & ~self.ev["done"]).to(gs.tc_float) / self.dt

    def _reward_hit(self):
        return (self.ev["hit"] | self.ev["out"]).to(gs.tc_float) / self.dt

    def _reward_fall(self):
        return (self.ev["fall"] & ~self.ev["hit"] & ~self.ev["out"]).to(gs.tc_float) / self.dt

    def _reward_crouch(self):
        """立ち姿勢より低い車高 (x 10)。くぐる時だけしゃがむように。"""
        return (self.h_nom - self.low.ride_h).clamp(min=0) * 10.0

    def _reward_lateral(self):
        return (self.low.base_pos[:, 1] - self.lane_yc).abs()

    def _reward_jump_cmd(self):
        """跳べの合図を出した (無駄に跳ばないように)。"""
        return self.ev["jump_cmd"].to(gs.tc_float) / self.dt

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.actions[:, :3] - self.last_actions[:, :3]), dim=-1)


@torch.inference_mode()
def evaluate_nav(env, policy):
    """本来のコース (段階づけ level 1) で, 全 env を一斉に置き直して 1 回ずつ走らせた結果。"""
    cu, lv = env.nc.get("curriculum"), env.level
    env.nc["curriculum"], env.level = None, 1.0
    obs = env.reset()
    n = env.num_envs
    first = {k: torch.zeros(n, device=gs.device) for k in ("success", "hit", "out", "fall", "timeout", "gates")}
    got = torch.zeros(n, dtype=torch.bool, device=gs.device)
    t = torch.zeros(n, device=gs.device)
    for i in range(int(env.max_episode_length) + 5):
        obs, _, _, _ = env.step(policy(obs["policy"]))
        o = env.last_outcome
        new = o["done"] & ~got
        for k in first:
            first[k] = torch.where(new, o[k].float(), first[k])
        t = torch.where(new, torch.full_like(t, (i + 1) * env.dt), t)
        got |= new
        if got.all():
            break
    env.nc["curriculum"], env.level = cu, lv
    out = {f"eval_{k}": round(float(v[got].mean()), 3) for k, v in first.items()}
    ok = got & (first["success"] > 0)
    out["eval_success_time_s"] = round(float(t[ok].mean()), 1) if ok.any() else None
    out["eval_envs"] = n
    return out
