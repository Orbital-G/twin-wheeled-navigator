"""二輪倒立 + 速度指令追従の環境 (Genesis, 並列)。rsl_rl の VecEnv インターフェースに合わせている。

タスク (v1): 倒れずに、前後速度 vx と旋回角速度 yaw_rate の指令に追従する。
行動 (4): [hip_R, hip_L, wheel_R, wheel_L] ∈ [-1, 1]  (cfg.py 参照)
観測:
  policy     (実機で取れるものだけ): 角速度, 重力方向, 指令, hip 角・角速度, 車輪角速度, 前回の行動
  privileged (critic だけ): ベースの並進速度, 高さ, ドメインランダム化の値
ドメインランダム化と外乱 (cfg の domain_rand): 質量, 重心, 摩擦, 車輪トルク, hip の PD, 遅れ, IMU の傾き, 押し
指令 (cfg の command): vx, yaw_rate は必ず。height (車高) と jump があれば足す (exp drive)。
  height: 胴体の高さの目標 m。観測は (h - 立ち姿勢の高さ) * 10
  jump  : 跳べという合図。合図から window_s の間だけ 1 → 0 へ減る値を観測に入れる (Pi でも同じ値を作る)
地形 (cfg の terrain, exp terrain): 縁石, 台, 凸凹, 山 (twr/terrain.py)。ロボットは地形を見ない (観測は平らな床と同じ)。
  車高は「胴体と左右の車輪の中心の高さの差 + 車輪の半径」(平らな床なら胴体の高さと同じ) で測る
傾いて曲がる (reward の lean): 胴体を遠心力とつり合う向き (tan = v * yaw_rate / g) に傾ける
"""
from __future__ import annotations

import math

import numpy as np
import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import inv_quat, transform_by_quat, xyz_to_quat

from .robot import ROOT, GenesisRobot, load_info, loop_table, knee_spring_torque, HIP_JOINTS, WHEEL_JOINTS
from .terrain import TerrainMap


def _rand(lo, hi, shape):
    return torch.rand(shape, dtype=gs.tc_float, device=gs.device) * (hi - lo) + lo


def _interp(x, xp, fp):
    """1 次元の線形補間 (torch)。xp は等間隔。fp: (n,) or (n, k)。"""
    i = ((x - xp[0]) / (xp[1] - xp[0])).clamp(0, len(xp) - 1)
    # 上の端ちょうど (float32 では len-1-1e-6 も len-1 に丸まる) でも i0+1 が表の外に出ないように
    i0 = i.floor().long().clamp(0, len(xp) - 2)
    w = (i - i0).unsqueeze(-1) if fp.dim() > 1 else (i - i0)
    return fp[i0] * (1 - w) + fp[i0 + 1] * w


class TwrEnv:
    def __init__(self, num_envs, cfgs, show_viewer=False, camera=False):
        self.cfgs = cfgs
        self.cfg = cfgs  # rsl_rl が参照する
        ec, self.oc, self.cc, self.rc = cfgs["env"], cfgs["obs"], cfgs["command"], cfgs["reward"]
        self.ec = ec
        self.num_envs = num_envs
        self.num_actions = 4
        self.device = gs.device
        self.dt = ec["control_dt"]
        self.max_episode_length = math.ceil(ec["episode_length_s"] / self.dt)
        self.cmd_names = ["vx", "wz"] + [k for k in ("height", "jump") if self.cc.get(k)]
        self.dr = cfgs.get("domain_rand") or {"enabled": False}
        self.use_dr = bool(self.dr.get("enabled", False))

        self.info = load_info(ROOT / ec["model"])
        if not ec.get("knee_spring", True):
            self.info.knee_spring = None   # 膝のばねを外した機体
        self.n_sub = int(ec["substeps"])
        self.scene = gs.Scene(
            # 膝のばね (<custom> の knee_spring) は膝の角度で力が変わるので, 物理の 1 刻みごとに力を計算し直す。
            # そのため Genesis の substeps は使わず, step() の中で n_sub 回 scene.step() を呼ぶ
            sim_options=gs.options.SimOptions(dt=self.dt / self.n_sub, substeps=1),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False, max_collision_pairs=32,
                                                  batch_links_info=self.use_dr, batch_dofs_info=self.use_dr),
            viewer_options=gs.options.ViewerOptions(camera_pos=(0.8, -0.8, 0.5), camera_lookat=(0, 0, 0.1)),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            show_viewer=show_viewer,
        )
        self.robot = GenesisRobot(self.scene, self.info)  # 床は MJCF の worldbody に入っている
        self.tc = cfgs.get("terrain")
        self.terrain = TerrainMap(self.tc, seed=self.tc.get("seed", 0)) if self.tc else None
        # 無地 (既定の模様は録画が重くなる)
        self.terrain_entity = self.scene.add_entity(self.terrain.genesis_morph(),
                                                    surface=gs.surfaces.Default(color=(0.62, 0.6, 0.56))) \
            if self.terrain else None
        self.cam = self.scene.add_camera(res=(480, 360), pos=(0.6, -0.6, 0.35), lookat=(0, 0, 0.1), fov=45,
                                         GUI=False) if camera else None
        self.scene.build(n_envs=num_envs)
        self.robot.post_build()
        self._setup_robot()
        self._alloc()
        self.reward_functions = {n: getattr(self, "_reward_" + n) for n in self.rc["scales"]}
        self.reward_scales = {n: s * self.dt for n, s in self.rc["scales"].items()}
        self.episode_sums = {n: torch.zeros(num_envs, dtype=gs.tc_float, device=gs.device) for n in self.reward_scales}
        self.reset()

    # ------------------------------------------------------------------ setup
    def _setup_robot(self):
        R, e, info = self.robot, self.robot.entity, self.info
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=gs.tc_float, device=gs.device)
        self.hip_dofs, self.wheel_dofs = R.hip_dofs, R.wheel_dofs
        e.set_dofs_kp([self.ec["hip_kp"]] * 2, self.hip_dofs)
        e.set_dofs_kv([self.ec["hip_kd"]] * 2, self.hip_dofs)
        e.set_dofs_force_range(-t(info.hip_torque_limit), t(info.hip_torque_limit), self.hip_dofs)
        self.hip_tau_lim = float(max(info.hip_torque_limit))
        self.hip_lo, self.hip_hi = t(info.hip_range[:, 0]), t(info.hip_range[:, 1])
        self.wheel_tau_max = t(info.wheel_torque_limit)
        self.spring_preload = t(R.spring_preload) if len(R.spring_dofs) else None
        self.base_z0 = float(info.base_init_pos[2])

        # リセット用: hip 角 → ループが閉じる受動関節角と車輪位置
        tab = loop_table(info.path)
        self.tab_hip = t(tab["hip"])
        self.tab = {s: {k: t(v) for k, v in tab[s].items()} for s in "RL"}
        # cfg で "auto" の値はモデルの可動域と届く車高から決め, 保存する cfgs に数字で書き戻す (Pi への書き出しも読む)
        lo, hi = float(info.hip_range[0, 0]), float(info.hip_range[0, 1])
        ec = self.ec
        if ec.get("hip_action_offset") == "auto":
            ec["hip_action_offset"] = round((lo + hi) / 2, 4)   # 可動域の真ん中
        if ec.get("hip_action_scale") == "auto":
            ec["hip_action_scale"] = round((hi - lo) / 2, 4)    # 可動域の半分の幅
        zb = -tab["R"]["wheel"][:, 2] + info.wheel_radius   # hip 角ごとの胴体の高さ (車輪が床の上)
        # 脚を縮める向きの hip の行動の符号 (胴体が一番低くなる hip 角が真ん中のどちら側か)
        self.crouch_sign = 1.0 if float(tab["hip"][int(zb.argmin())]) > (lo + hi) / 2 else -1.0
        hc = self.cc.get("height")
        if hc and hc.get("range") == "auto":
            m = hc.get("margin", 0.008)
            hc["range"] = [round(float(zb.min()) + m, 4), round(float(zb.max()) - m, 4)]
        q = lambda n: e.get_joint(n).qs_idx_local[0]
        self.q_idx = {s: {"hip": q(f"hip_{s}"), "knee": q(f"knee_passive_{s}"), "rocker": q(f"spring_{s}")}
                      for s in "RL"}
        self.init_qpos = e.get_qpos()[0].clone() if e.get_qpos().dim() > 1 else e.get_qpos().clone()
        self.init_qpos[:3] = t(info.base_init_pos)
        self.init_qpos[3:7] = t([1, 0, 0, 0])
        self.gravity_dir = t([0.0, 0.0, -1.0])
        if self.terrain:
            T = self.terrain
            self.ground_hf = t(T.hf)
            self.ground_pool = t(T.pooled_max(info.wheel_radius))   # 車輪の下の地面 (車輪の半径の窓の最大)
            self.spawn_xy, self.spawn_z = t(T.spawn_xy), t(T.spawn_z)
            self.terrain_origin = t(T.origin)

        # ドメインランダム化で使う元の値
        L = R.base_link
        self.base_link_idx = L.idx
        self.base_mass0 = float(e.get_links_mass([L.idx_local]).flatten()[0])
        self.base_com0 = e.get_links_COM([L.idx_local]).reshape(-1, 3)[0].clone()
        names = [l.name for l in e.links]
        self.fric_links = [names.index(n) for n in ("world", "wheel_R", "wheel_L")]  # 床は world に付いている
        self.wheel_links = [names.index(n) for n in ("wheel_R", "wheel_L")]
        self.ride_h = torch.full((self.num_envs,), self.base_z0, dtype=gs.tc_float, device=gs.device)
        self.wheel_ground = torch.zeros((self.num_envs, 2), dtype=gs.tc_float, device=gs.device)
        # 指令の観測の変換: (指令 - offset) * scale
        s = self.oc["scales"]
        off = {"vx": 0.0, "wz": 0.0, "height": self.base_z0, "jump": 0.0}
        sc = {"vx": s["lin_vel"], "wz": s["yaw_rate"], "height": s.get("height", 10.0), "jump": 1.0}
        self.cmd_offset = t([off[k] for k in self.cmd_names])
        self.cmd_scale = t([sc[k] for k in self.cmd_names])
        self.hip_stance = float(self.ec.get("hip_stance", 0.0))
        self.hip_offset = float(self.ec.get("hip_action_offset", self.hip_stance))

    def _alloc(self):
        n, z = self.num_envs, lambda *s: torch.zeros((self.num_envs, *s), dtype=gs.tc_float, device=gs.device)
        self.actions, self.last_actions = z(4), z(4)
        self.commands = z(len(self.cmd_names))
        self.cmd_target = z(2)   # vx, wz の目標。cc["accel"] がある時, commands はここへ一定の加速度で近づく
        self.jump_elapsed = torch.full((n,), 1e3, dtype=gs.tc_float, device=gs.device)  # 合図からの秒数
        self.in_air = torch.zeros(n, dtype=torch.bool, device=gs.device)
        self.wheel_clear = z()
        self.jump_landed = torch.zeros(n, dtype=torch.bool, device=gs.device)
        self.jump_peak = z()
        self.jump_air_t = z()
        self.jump_stats = {"n": 0, "air": 0, "gain_sum": 0.0}
        self.base_pos, self.base_quat = z(3), z(4)
        self.base_lin_vel, self.base_ang_vel, self.projected_gravity = z(3), z(3), z(3)
        self.hip_pos, self.hip_vel, self.wheel_vel = z(2), z(2), z(2)
        self.rew_buf = z()
        self.reset_buf = torch.ones(n, dtype=torch.bool, device=gs.device)
        self.terminated = torch.zeros(n, dtype=torch.bool, device=gs.device)
        self.episode_length_buf = torch.zeros(n, dtype=gs.tc_int, device=gs.device)
        self.extras = {"log": {}}
        # 行動の履歴 (遅れの再現): act_hist[:, k] = k 周期前の行動
        self.act_hist = torch.zeros((n, 3, 4), dtype=gs.tc_float, device=gs.device)
        lat0 = 1 if self.ec["simulate_action_latency"] else 0
        self.latency = torch.full((n,), lat0, dtype=torch.long, device=gs.device)
        self.wheel_scale = torch.ones((n, 1), dtype=gs.tc_float, device=gs.device)
        self.imu_quat = torch.zeros((n, 4), dtype=gs.tc_float, device=gs.device)
        self.imu_quat[:, 0] = 1.0
        self.dr_obs = z(10)  # critic に見せる値 (正規化済み)
        self.knee_scale = torch.ones(n, dtype=gs.tc_float, device=gs.device)  # 膝のばねの強さの比 (ばらつき)
        self.push_count = 0

    # ------------------------------------------------------------------ step
    def step(self, actions):
        self.raw_actions = actions            # 方策の生の出力 (±1 を超えた分は使われない)
        self.actions = torch.clip(actions, -1.0, 1.0)
        self.act_hist = torch.roll(self.act_hist, 1, dims=1)
        self.act_hist[:, 0] = self.actions
        a = self.act_hist[torch.arange(self.num_envs, device=gs.device), self.latency]
        e = self.robot.entity
        hip_tgt = torch.clip(self.hip_offset + a[:, :2] * self.ec["hip_action_scale"], self.hip_lo, self.hip_hi)
        e.control_dofs_position(hip_tgt, self.hip_dofs)
        self.hip_tgt = hip_tgt
        e.control_dofs_force(a[:, 2:] * self.wheel_tau_max * self.wheel_scale, self.wheel_dofs)
        if self.use_dr and self.dr["push_interval_s"] > 0:
            self._push()
        for _ in range(self.n_sub):
            if self.spring_preload is not None:
                e.control_dofs_force(self.spring_preload.expand(self.num_envs, -1), self.robot.spring_dofs)
            if self.info.knee_spring is not None:
                qk = e.get_dofs_position(self.robot.knee_dofs)
                tau = knee_spring_torque(qk, self.info.knee_spring) * self.knee_scale.unsqueeze(-1)
                e.control_dofs_force(tau, self.robot.knee_dofs)
            self.scene.step()

        self.episode_length_buf += 1
        self._update_state()
        self._update_jump()

        self.rew_buf.zero_()
        timeout = self.episode_length_buf >= self.max_episode_length
        self.terminated = self._check_termination()
        for name, fn in self.reward_functions.items():
            r = fn() * self.reward_scales[name]
            self.rew_buf += r
            self.episode_sums[name] += r

        k = int(self.cc["resampling_time_s"] / self.dt)
        self._resample_commands((self.episode_length_buf % k) == 0)
        self.ramp_commands()

        self.reset_buf = self.terminated | timeout
        self.extras["time_outs"] = timeout.to(gs.tc_float)
        self.extras["log"] = {
            "/err/lin_vel": torch.abs(self.commands[:, 0] - self.base_lin_vel[:, 0]).mean(),
            "/err/yaw_rate": torch.abs(self.commands[:, 1] - self.base_ang_vel[:, 2]).mean(),
        }
        if "height" in self.cmd_names:
            self.extras["log"]["/err/height"] = torch.abs(self.h_target - self.ride_h).mean()
        if "jump" in self.cmd_names and self.jump_stats["n"]:
            js = self.jump_stats
            self.extras["log"]["/jump/air_rate"] = js["air"] / js["n"]
            self.extras["log"]["/jump/clear_cm"] = 100 * js["gain_sum"] / js["n"]
        self._reset_idx(self.reset_buf)
        self.last_actions = self.actions.clone()
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    def _update_state(self):
        L = self.robot.base_link
        self.base_pos = L.get_pos()
        self.base_quat = L.get_quat()
        iq = inv_quat(self.base_quat)
        self.base_lin_vel = transform_by_quat(L.get_vel(), iq)
        self.base_ang_vel = transform_by_quat(L.get_ang(), iq)
        self.projected_gravity = transform_by_quat(self.gravity_dir.expand(self.num_envs, -1), iq)
        e = self.robot.entity
        self.hip_pos = e.get_dofs_position(self.hip_dofs)
        self.hip_vel = e.get_dofs_velocity(self.hip_dofs)
        self.wheel_vel = e.get_dofs_velocity(self.wheel_dofs)
        wp = e.get_links_pos()[:, self.wheel_links]
        self.wheel_pos = wp
        # 車高 = 胴体と車輪の中心の高さの差 + 半径 (平らな床なら胴体の高さ)
        self.ride_h = self.base_pos[:, 2] - wp[:, :, 2].mean(-1) + self.info.wheel_radius
        self.wheel_ground = self.ground_at(wp[..., :2], pooled=True)

    def ground_at(self, xy, pooled=False):
        """地面の高さ (地形の外は 0)。xy: (..., 2)"""
        if self.terrain is None:
            return torch.zeros(xy.shape[:-1], dtype=gs.tc_float, device=gs.device)
        hf = self.ground_pool if pooled else self.ground_hf
        ij = torch.round((xy - self.terrain_origin) / self.terrain.hs).long()
        n0, n1 = hf.shape
        inside = (ij[..., 0] >= 0) & (ij[..., 0] < n0) & (ij[..., 1] >= 0) & (ij[..., 1] < n1)
        v = hf[ij[..., 0].clamp(0, n0 - 1), ij[..., 1].clamp(0, n1 - 1)]
        return torch.where(inside, v, torch.zeros_like(v))

    def body_bottom_clearance(self):
        """胴体の箱の下の 4 隅のうち, 一番床に近いものと床とのすきま [m]。"""
        if not hasattr(self, "_box_corners"):
            b = self.ec["body_box"]
            c, h = torch.tensor(b["pos"], dtype=gs.tc_float, device=gs.device), torch.tensor(b["half"], dtype=gs.tc_float, device=gs.device)
            sx = torch.tensor([1, 1, -1, -1], dtype=gs.tc_float, device=gs.device)
            sy = torch.tensor([1, -1, 1, -1], dtype=gs.tc_float, device=gs.device)
            self._box_corners = torch.stack([c[0] + sx * h[0], c[1] + sy * h[1], (c[2] - h[2]).expand(4)], -1)  # (4, 3)
        n = self.base_pos.shape[0]
        q = self.base_quat[:, None, :].expand(n, 4, 4).reshape(-1, 4)
        p = transform_by_quat(self._box_corners.expand(n, 4, 3).reshape(-1, 3), q).reshape(n, 4, 3) + self.base_pos[:, None, :]
        gz = self.ground_at(p[..., :2])
        return (p[..., 2] - gz).min(-1).values

    def _check_termination(self):
        tilt = torch.acos(torch.clamp(-self.projected_gravity[:, 2], -1, 1))
        gz = self.ground_at(self.base_pos[:, :2])
        bad = (tilt > self.ec["max_tilt"]) | (self.base_pos[:, 2] - gz < self.ec["min_base_height"])
        if self.ec.get("body_clearance") is not None:
            bad |= self.body_bottom_clearance() < self.ec["body_clearance"]
        bad |= self.scene.rigid_solver.get_error_envs_mask().bool()
        bad |= ~torch.isfinite(self.base_pos).all(-1)
        return bad

    # ------------------------------------------------------------------ obs
    def get_observations(self):
        s, nz = self.oc["scales"], self.oc["noise"]

        def noisy(x, key):
            if not self.oc["add_noise"]:
                return x
            return x + (torch.rand_like(x) * 2 - 1) * nz[key]

        policy = torch.cat([
            noisy(self.base_ang_vel, "ang_vel") * s["ang_vel"],
            noisy(transform_by_quat(self.projected_gravity, self.imu_quat), "gravity"),
            (self.commands - self.cmd_offset) * self.cmd_scale,
            noisy(self.hip_pos, "hip_pos") * s["hip_pos"],
            noisy(self.hip_vel, "hip_vel") * s["hip_vel"],
            noisy(self.wheel_vel, "wheel_vel") * s["wheel_vel"],
            self.last_actions,
        ], dim=-1)
        priv = [self.base_lin_vel * s["lin_vel"], (self.ride_h.unsqueeze(-1) - self.base_z0) * 10.0, self.dr_obs]
        if self.terrain is not None:   # critic には車輪の下の地面の高さ (胴体から見た差) も見せる
            priv.append(((self.wheel_ground - self.wheel_pos[:, :, 2] + self.info.wheel_radius) * 20.0).clamp(-2, 2))
        priv = torch.cat(priv, dim=-1)
        return TensorDict({"policy": policy, "privileged": priv}, batch_size=[self.num_envs])

    # ------------------------------------------------------------------ reset
    def ramp_commands(self):
        """commands の vx, wz を cmd_target へ cc["accel"] の速さで近づける (実機の Pi と同じ)。"""
        acc = self.cc.get("accel")
        if acc is None:
            return
        step = torch.tensor(acc, dtype=gs.tc_float, device=gs.device) * self.dt
        self.commands[:, :2] += torch.clamp(self.cmd_target - self.commands[:, :2], -step, step)

    def _resample_commands(self, mask):
        n = self.num_envs
        c = torch.stack([_rand(*self.cc["lin_vel_x"], (n,)), _rand(*self.cc["yaw_rate"], (n,))], dim=-1)
        c *= (torch.rand(n, device=gs.device) > self.cc["zero_prob"]).unsqueeze(-1)
        self.cmd_target[:] = torch.where(mask.unsqueeze(-1), c, self.cmd_target)
        if self.cc.get("accel") is None:
            self.commands[:, :2] = self.cmd_target
        if "height" in self.cmd_names:
            hc = self.cc["height"]
            h = _rand(*hc["range"], (n,))
            h = torch.where(torch.rand(n, device=gs.device) < hc["nominal_prob"], torch.full_like(h, self.base_z0), h)
            i = self.cmd_names.index("height")
            self.commands[:, i] = torch.where(mask, h, self.commands[:, i])

    @property
    def h_target(self):
        if "height" in self.cmd_names:
            return self.commands[:, self.cmd_names.index("height")]
        return torch.full((self.num_envs,), self.base_z0, dtype=gs.tc_float, device=gs.device)

    @property
    def jumping(self):
        """合図から window_s の間。"""
        if "jump" not in self.cmd_names:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=gs.device)
        return self.jump_elapsed < self.cc["jump"]["window_s"]

    @property
    def jump_active(self):
        """合図の間で, まだ着地していない。"""
        return self.jumping & ~self.jump_landed

    def _update_jump(self):
        # 両輪の中心が地面から半径 + 4 mm より上。接触力は 1 ステップごとにちらつくので使わない
        was_air = self.in_air
        wz = self.wheel_pos[:, :, 2] - self.wheel_ground
        self.wheel_clear = (wz - self.info.wheel_radius).min(-1).values * (self.episode_length_buf > int(0.3 / self.dt))
        self.in_air = self.wheel_clear > 0.004
        if "jump" not in self.cmd_names:
            return
        jc = self.cc["jump"]
        was = self.jumping
        self.jump_elapsed += self.dt
        # 終わった跳躍を集計
        ended = was & ~self.jumping
        if ended.any():
            self.jump_stats["n"] += int(ended.sum())
            self.jump_stats["air"] += int((ended & (self.jump_air_t > 0.05)).sum())
            self.jump_stats["gain_sum"] += float((self.jump_peak[ended]).sum())
        # 新しい合図 (置いた直後と, 前の跳躍の後の着地の間は出さない)
        ok = (~self.jumping) & (self.jump_elapsed > jc["window_s"] + jc["min_gap_s"]) & \
             (self.episode_length_buf > int(1.0 / self.dt))
        new = ok & (torch.rand(self.num_envs, device=gs.device) < self.dt / jc["interval_s"])
        self.jump_elapsed = torch.where(new, torch.zeros_like(self.jump_elapsed), self.jump_elapsed)
        self.jump_peak = torch.where(new, torch.zeros_like(self.jump_peak), self.jump_peak)
        self.jump_air_t = torch.where(new, torch.zeros_like(self.jump_air_t), self.jump_air_t)
        self.jump_landed &= ~new
        # 1 回目の着地。合図 1 回につき跳ぶのは 1 回。land_after_s より前 (縮める間) に一瞬浮いて着いたのは数えない
        late = self.jump_elapsed > jc.get("land_after_s", 0.0)
        self.jump_landed |= self.jumping & was_air & ~self.in_air & late
        act = self.jump_active
        gain = self.wheel_clear.clamp(min=0)   # 跳んだ高さ = 低い方の車輪が床から離れた高さ
        self.jump_peak = torch.where(act, torch.maximum(self.jump_peak, gain), self.jump_peak)
        self.jump_air_t += (act & self.in_air).to(gs.tc_float) * self.dt
        i = self.cmd_names.index("jump")
        # 観測の合図は着地に関係なく window_s の間出す (Pi は着地を知らないので同じにする)。報酬だけ着地で止める
        jumping = self.jumping
        self.commands[:, i] = torch.where(jumping, 1.0 - self.jump_elapsed / jc["window_s"], torch.zeros_like(gain))

    def _reset_idx(self, mask):
        if not mask.any():
            return
        n, ec = self.num_envs, self.ec
        qpos = self.init_qpos.expand(n, -1).clone()
        # hip をランダムにし、受動関節はループが閉じる値に置く
        hip = torch.clip(self.hip_stance + _rand(-ec["init_hip_noise"], ec["init_hip_noise"], (n, 2)),
                         self.hip_lo, self.hip_hi)
        wheel_rel = []
        for i, s in enumerate("RL"):
            qi, tb = self.q_idx[s], self.tab[s]
            qpos[:, qi["hip"]] = hip[:, i]
            qpos[:, qi["knee"]] = _interp(hip[:, i], self.tab_hip, tb["knee"])
            qpos[:, qi["rocker"]] = _interp(hip[:, i], self.tab_hip, tb["rocker"])
            wheel_rel.append(_interp(hip[:, i], self.tab_hip, tb["wheel"]))
        # 胴体の傾き (roll, pitch) と向き (yaw)
        rpy = torch.stack([_rand(-ec["init_tilt_noise"], ec["init_tilt_noise"], (n,)),
                           _rand(-ec["init_tilt_noise"], ec["init_tilt_noise"], (n,)),
                           _rand(-1, 1, (n,)) * ec.get("spawn_yaw", math.pi)], dim=-1)
        quat = xyz_to_quat(rpy, rpy=True)
        qpos[:, 3:7] = quat
        # 車輪の一番低い所が床 + drop_margin に来るようにベースの高さを決める
        wz = torch.stack([transform_by_quat(w, quat)[:, 2] for w in wheel_rel], dim=-1)
        qpos[:, 2] = -(wz.min(-1).values - self.info.wheel_radius) + ec["drop_margin"]
        qpos[:, :2] = 0.0
        if ec.get("fixed_spawn"):      # 録画: 原点に +x 向き
            rpy[:, 2] = 0.0
            quat = xyz_to_quat(rpy, rpy=True)
            qpos[:, 3:7] = quat
        elif self.terrain is not None:   # 地形の上の平らな所 (地面か台の上) に置く
            k = torch.randint(0, len(self.spawn_z), (n,), device=gs.device)
            qpos[:, :2] = self.spawn_xy[k]
            qpos[:, 2] += self.spawn_z[k]

        e = self.robot.entity
        e.set_qpos(qpos, envs_idx=mask, zero_velocity=True)
        vel = torch.zeros((n, e.n_dofs), dtype=gs.tc_float, device=gs.device)
        vel[:, :6] = _rand(-ec["init_vel_noise"], ec["init_vel_noise"], (n, 6))
        vel[:, 2] = 0.0
        e.set_dofs_velocity(vel, envs_idx=mask)

        self.last_actions.masked_fill_(mask.unsqueeze(-1), 0.0)
        self.actions.masked_fill_(mask.unsqueeze(-1), 0.0)
        self.act_hist.masked_fill_(mask.view(-1, 1, 1), 0.0)
        if self.use_dr:
            self._randomize(mask)
        self.episode_length_buf.masked_fill_(mask, 0)
        if self.cc.get("accel") is not None:   # 止まった状態から指令をなだらかに上げる
            self.commands[:, :2].masked_fill_(mask.unsqueeze(-1), 0.0)
        self._resample_commands(mask)
        self.jump_elapsed.masked_fill_(mask, 1e3)
        self.jump_landed.masked_fill_(mask, False)
        if "jump" in self.cmd_names:
            self.commands[:, self.cmd_names.index("jump")].masked_fill_(mask, 0.0)

        cnt = mask.sum().clamp(min=1)
        self.extras["episode"] = {f"rew_{k}": (v * mask).sum() / cnt / ec["episode_length_s"]
                                  for k, v in self.episode_sums.items()}
        for v in self.episode_sums.values():
            v.masked_fill_(mask, 0.0)

    # ------------------------------------------------------------------ domain randomization
    def _randomize(self, mask):
        """mask の env の物理パラメータを引き直す。"""
        d, n, e = self.dr, self.num_envs, self.robot.entity
        u = lambda r, shape=(n,): _rand(r[0], r[1], shape)
        idx = mask.nonzero().flatten()  # Genesis の setter には番号で渡す (値も選んだ env の分だけ)
        if idx.numel() == 0:
            return
        # 質量と重心 (胴体)
        dm = u(d["base_mass_add"])
        self.scene.rigid_solver.set_links_mass((self.base_mass0 + dm)[idx].unsqueeze(-1), [self.base_link_idx],
                                               envs_idx=idx, scale_inertia=True)
        w = torch.as_tensor(d["base_com_shift"], dtype=gs.tc_float, device=gs.device)
        dc = (torch.rand((n, 3), dtype=gs.tc_float, device=gs.device) * 2 - 1) * w
        e.set_links_COM((self.base_com0 + dc)[idx].unsqueeze(1), [self.robot.base_link.idx_local], envs_idx=idx)
        # 摩擦 (接触の摩擦は 2 つの geom の大きい方なので, 床と車輪に同じ比を掛ける)
        fr = u(d["friction"])
        e.set_friction_ratio(fr[idx].unsqueeze(-1).expand(-1, len(self.fric_links)).contiguous(), self.fric_links,
                             envs_idx=idx)
        if self.terrain_entity is not None:
            self.terrain_entity.set_friction_ratio(fr[idx].unsqueeze(-1).contiguous(), [0], envs_idx=idx)
        # モータ
        ws = u(d["wheel_torque_scale"])
        kp, kd = u(d["hip_kp_scale"]), u(d["hip_kd_scale"])
        e.set_dofs_kp((kp * self.ec["hip_kp"])[idx].unsqueeze(-1).expand(-1, 2).contiguous(), self.hip_dofs, envs_idx=idx)
        e.set_dofs_kv((kd * self.ec["hip_kd"])[idx].unsqueeze(-1).expand(-1, 2).contiguous(), self.hip_dofs, envs_idx=idx)
        lat = torch.randint(d["latency_steps"][0], d["latency_steps"][1] + 1, (n,), device=gs.device)
        ks = u(d.get("knee_spring_scale", [1.0, 1.0]))
        # IMU の取り付け誤差 (roll, pitch)
        tilt = (torch.rand((n, 3), dtype=gs.tc_float, device=gs.device) * 2 - 1) * d["imu_tilt"]
        tilt[:, 2] = 0.0
        iq = xyz_to_quat(tilt, rpy=True)

        m1 = mask.unsqueeze(-1)
        self.wheel_scale = torch.where(m1, ws.unsqueeze(-1), self.wheel_scale)
        self.latency = torch.where(mask, lat, self.latency)
        self.imu_quat = torch.where(m1, iq, self.imu_quat)
        self.knee_scale = torch.where(mask, ks, self.knee_scale)
        c = lambda x, r: (x - (r[0] + r[1]) / 2) / ((r[1] - r[0]) / 2)  # [-1, 1] に
        obs = torch.stack([c(dm, d["base_mass_add"]), dc[:, 0] / w[0], dc[:, 1] / w[1], dc[:, 2] / w[2],
                           c(fr, d["friction"]), c(ws, d["wheel_torque_scale"]), c(kp, d["hip_kp_scale"]),
                           c(kd, d["hip_kd_scale"]), c(lat.to(gs.tc_float), d["latency_steps"]),
                           c(ks, d.get("knee_spring_scale", [0.0, 2.0]))], dim=-1)
        self.dr_obs = torch.where(m1, obs, self.dr_obs)

    def _push(self):
        """平均 push_interval_s 秒に 1 回, 胴体の速度を突然変える (押された時の再現)。"""
        d, n = self.dr, self.num_envs
        mask = torch.rand(n, device=gs.device) < self.dt / d["push_interval_s"]
        mask &= self.episode_length_buf > int(1.0 / self.dt)  # 置いた直後は押さない
        e = self.robot.entity
        vel = e.get_dofs_velocity()
        dv = torch.zeros_like(vel)
        dv[:, 0:2] = (torch.rand((n, 2), dtype=gs.tc_float, device=gs.device) * 2 - 1) * d["push_lin_vel"]
        dv[:, 3:6] = (torch.rand((n, 3), dtype=gs.tc_float, device=gs.device) * 2 - 1) * d["push_ang_vel"]
        e.set_dofs_velocity(vel + dv, envs_idx=mask)

    def reset(self):
        self._reset_idx(torch.ones(self.num_envs, dtype=torch.bool, device=gs.device))
        self._update_state()
        return self.get_observations()

    # ------------------------------------------------------------------ rewards
    def _reward_tracking_lin_vel(self):
        return torch.exp(-torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0]) / self.rc["tracking_sigma"])

    def _reward_tracking_yaw_rate(self):
        return torch.exp(-torch.square(self.commands[:, 1] - self.base_ang_vel[:, 2]) / self.rc["tracking_sigma"])

    def lean_target(self):
        """遠心力とつり合う傾き: 重力の向き (胴体座標) の y の目標。左に曲がりながら前に進むと左に傾く (g_y > 0)。"""
        a = (self.base_lin_vel[:, 0] * self.base_ang_vel[:, 2]).clamp(-self.rc["lean_max_acc"], self.rc["lean_max_acc"])
        return a / torch.sqrt(a * a + 9.81 ** 2)

    def _reward_upright(self):
        g = self.projected_gravity
        if self.rc.get("lean_max_acc"):
            return torch.square(g[:, 0]) + torch.square(g[:, 1] - self.lean_target())
        return torch.sum(torch.square(g[:, :2]), dim=-1)

    def _reward_tracking_lean(self):
        e = torch.square(self.projected_gravity[:, 1] - self.lean_target())
        return torch.exp(-e / self.rc["lean_sigma"])

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=-1)

    def _reward_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2]) * ~self.jumping

    def _reward_base_height(self):
        return torch.square(self.ride_h - self.h_target) * ~self.jumping

    def _reward_tracking_height(self):
        e = torch.square(self.ride_h - self.h_target)
        return torch.exp(-e / self.rc.get("height_sigma", 1e-3)) * ~self.jumping

    def _reward_jump_height(self):
        """合図の間に車輪を床から離す (5 cm で頭打ち)。胴体の高さで褒めると, 脚を伸ばして背伸びするだけで貰えてしまう。"""
        return self.wheel_clear.clamp(0, 0.05) / 0.05 * self.jump_active

    def _reward_jump_air(self):
        """合図の間に両輪が床から離れて, 胴体が目標の高さより上にある (脚を縮めて車輪を浮かせるだけでは貰えない)。"""
        up = self.ride_h + self.wheel_clear > self.h_target + 0.01
        return (self.in_air & self.jump_active & up).to(gs.tc_float)

    def _reward_jump_ref(self):
        """跳び方の手本: 合図から ref_s[0] 秒は脚を縮め切り, 次の ref_s[1] 秒は伸ばし切る腰の行動を褒める。
        ノイズの小さい滑らかな方策は, 縮めてから伸ばす 2 段の動きに偶然たどり着かないので, 行動そのものに手がかりを出す。
        (手本の時間は cfg の jump_ref_s)"""
        t0, t1 = self.rc.get("jump_ref_s", [0.2, 0.2])
        e = self.jump_elapsed
        d = torch.where(e < t0, 1.0, -1.0) * self.crouch_sign
        on = self.jump_active & (e < t0 + t1)
        # 0..1 の一次式。clamp(0, 1) だと反対向きにいる間はノイズで少し動いても差が出ず, 向きを変える手がかりにならない
        return ((self.actions[:, :2] * d[:, None] + 1.0) / 2).mean(-1) * on

    def _reward_air_no_cmd(self):
        """合図が無いのに, または着地した後にもう一度跳ねている (罰)。"""
        return (self.in_air & ~self.jump_active).to(gs.tc_float)

    def _reward_yaw_rate_sq(self):
        """旋回の指令とのずれの二乗。exp の追従報酬は大きくずれると平らになり, 回り続ける癖から戻れないので足す。"""
        return torch.square(self.commands[:, 1] - self.base_ang_vel[:, 2])

    def _reward_hip_pos(self):
        return torch.sum(torch.square(self.hip_pos - self.hip_stance), dim=-1)

    def _reward_hip_vel(self):
        """腰の角速度の二乗。加速の時に脚を一気に蹴り出す動きを抑える。"""
        return torch.sum(torch.square(self.hip_vel), dim=-1)

    def _reward_hip_sym(self):
        return torch.square(self.hip_pos[:, 0] - self.hip_pos[:, 1])

    def _smooth_gate(self):
        """smooth_free_jump: 跳ぶ合図の間 (着地まで含む) は滑らかさの罰を外す。跳ぶ・着地するには一瞬だけ上限のトルクが要る。"""
        if self.rc.get("smooth_free_jump"):
            return (~self.jumping).to(gs.tc_float)
        return 1.0

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.actions - self.last_actions), dim=-1) * self._smooth_gate()

    def _reward_hip_torque(self):
        """腰のトルク (PD の式から, 上限で割った値) の二乗。振り切りで支えないように。"""
        lim = self.hip_tau_lim
        tau = (self.ec["hip_kp"] * (self.hip_tgt - self.hip_pos) - self.ec["hip_kd"] * self.hip_vel).clamp(-lim, lim)
        return torch.sum(torch.square(tau / lim), dim=-1) * self._smooth_gate()

    def _reward_action_clip(self):
        """方策の出力が ±1 を超えた分 (3 で頭打ち)。出力を大きくして振り切るのを防ぐ。"""
        return torch.sum(torch.square((self.raw_actions.abs() - 1.0).clamp(0.0, 3.0)), dim=-1)

    def _reward_wheel_torque(self):
        return torch.sum(torch.square(self.actions[:, 2:]), dim=-1)

    def _reward_termination(self):
        return self.terminated.to(gs.tc_float)

    # ------------------------------------------------------------------ camera
    def render_follow(self, env_idx=0, dist=0.7, elev_deg=20.0, azim_deg=-60.0):
        p = self.base_pos[env_idx].cpu().numpy()
        e, a = math.radians(elev_deg), math.radians(azim_deg)
        off = dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        look = np.array([p[0], p[1], 0.1])
        self.cam.set_pose(pos=look + off, lookat=look)
        return self.cam.render()[0]
