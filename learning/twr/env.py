"""二輪倒立 + 速度指令追従の環境 (Genesis, 並列)。rsl_rl の VecEnv インターフェースに合わせている。

タスク (v1): 倒れずに、前後速度 vx と旋回角速度 yaw_rate の指令に追従する。
行動 (4): [hip_R, hip_L, wheel_R, wheel_L] ∈ [-1, 1]  (cfg.py 参照)
観測:
  policy     (実機で取れるものだけ): 角速度, 重力方向, 指令, hip 角・角速度, 車輪角速度, 前回の行動
  privileged (critic だけ): ベースの並進速度, 高さ, ドメインランダム化の値
ドメインランダム化と外乱 (cfg の domain_rand): 質量, 重心, 摩擦, 車輪トルク, hip の PD, 遅れ, IMU の傾き, 押し
"""
from __future__ import annotations

import math

import numpy as np
import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import inv_quat, transform_by_quat, xyz_to_quat

from .robot import ROOT, GenesisRobot, load_info, loop_table, HIP_JOINTS, WHEEL_JOINTS


def _rand(lo, hi, shape):
    return torch.rand(shape, dtype=gs.tc_float, device=gs.device) * (hi - lo) + lo


def _interp(x, xp, fp):
    """1 次元の線形補間 (torch)。xp は等間隔。fp: (n,) or (n, k)。"""
    i = ((x - xp[0]) / (xp[1] - xp[0])).clamp(0, len(xp) - 1 - 1e-6)
    i0 = i.floor().long()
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
        self.dr = cfgs.get("domain_rand") or {"enabled": False}
        self.use_dr = bool(self.dr.get("enabled", False))

        self.info = load_info(ROOT / ec["model"])
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=ec["substeps"]),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False, max_collision_pairs=16,
                                                  batch_links_info=self.use_dr, batch_dofs_info=self.use_dr),
            viewer_options=gs.options.ViewerOptions(camera_pos=(0.8, -0.8, 0.5), camera_lookat=(0, 0, 0.1)),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            show_viewer=show_viewer,
        )
        self.robot = GenesisRobot(self.scene, self.info)  # 床は MJCF の worldbody に入っている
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
        self.hip_lo, self.hip_hi = t(info.hip_range[:, 0]), t(info.hip_range[:, 1])
        self.wheel_tau_max = t(info.wheel_torque_limit)
        self.spring_preload = t(R.spring_preload) if len(R.spring_dofs) else None
        self.base_z0 = float(info.base_init_pos[2])

        # リセット用: hip 角 → ループが閉じる受動関節角と車輪位置
        tab = loop_table(info.path)
        self.tab_hip = t(tab["hip"])
        self.tab = {s: {k: t(v) for k, v in tab[s].items()} for s in "RL"}
        q = lambda n: e.get_joint(n).qs_idx_local[0]
        self.q_idx = {s: {"hip": q(f"hip_{s}"), "knee": q(f"knee_passive_{s}"), "rocker": q(f"spring_{s}")}
                      for s in "RL"}
        self.init_qpos = e.get_qpos()[0].clone() if e.get_qpos().dim() > 1 else e.get_qpos().clone()
        self.init_qpos[:3] = t(info.base_init_pos)
        self.init_qpos[3:7] = t([1, 0, 0, 0])
        self.gravity_dir = t([0.0, 0.0, -1.0])

        # ドメインランダム化で使う元の値
        L = R.base_link
        self.base_link_idx = L.idx
        self.base_mass0 = float(e.get_links_mass([L.idx_local]).flatten()[0])
        self.base_com0 = e.get_links_COM([L.idx_local]).reshape(-1, 3)[0].clone()
        names = [l.name for l in e.links]
        self.fric_links = [names.index(n) for n in ("world", "wheel_R", "wheel_L")]  # 床は world に付いている

    def _alloc(self):
        n, z = self.num_envs, lambda *s: torch.zeros((self.num_envs, *s), dtype=gs.tc_float, device=gs.device)
        self.actions, self.last_actions = z(4), z(4)
        self.commands = z(2)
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
        self.dr_obs = z(9)  # critic に見せる値 (正規化済み)
        self.push_count = 0

    # ------------------------------------------------------------------ step
    def step(self, actions):
        self.actions = torch.clip(actions, -1.0, 1.0)
        self.act_hist = torch.roll(self.act_hist, 1, dims=1)
        self.act_hist[:, 0] = self.actions
        a = self.act_hist[torch.arange(self.num_envs, device=gs.device), self.latency]
        e = self.robot.entity
        hip_tgt = torch.clip(a[:, :2] * self.ec["hip_action_scale"], self.hip_lo, self.hip_hi)
        e.control_dofs_position(hip_tgt, self.hip_dofs)
        e.control_dofs_force(a[:, 2:] * self.wheel_tau_max * self.wheel_scale, self.wheel_dofs)
        if self.use_dr and self.dr["push_interval_s"] > 0:
            self._push()
        if self.spring_preload is not None:
            e.control_dofs_force(self.spring_preload.expand(self.num_envs, -1), self.robot.spring_dofs)
        self.scene.step()

        self.episode_length_buf += 1
        self._update_state()

        self.rew_buf.zero_()
        timeout = self.episode_length_buf >= self.max_episode_length
        self.terminated = self._check_termination()
        for name, fn in self.reward_functions.items():
            r = fn() * self.reward_scales[name]
            self.rew_buf += r
            self.episode_sums[name] += r

        k = int(self.cc["resampling_time_s"] / self.dt)
        self._resample_commands((self.episode_length_buf % k) == 0)

        self.reset_buf = self.terminated | timeout
        self.extras["time_outs"] = timeout.to(gs.tc_float)
        self.extras["log"] = {
            "/err/lin_vel": torch.abs(self.commands[:, 0] - self.base_lin_vel[:, 0]).mean(),
            "/err/yaw_rate": torch.abs(self.commands[:, 1] - self.base_ang_vel[:, 2]).mean(),
        }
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

    def _check_termination(self):
        tilt = torch.acos(torch.clamp(-self.projected_gravity[:, 2], -1, 1))
        bad = (tilt > self.ec["max_tilt"]) | (self.base_pos[:, 2] < self.ec["min_base_height"])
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

        cmd_scale = torch.tensor([s["lin_vel"], s["yaw_rate"]], device=gs.device, dtype=gs.tc_float)
        policy = torch.cat([
            noisy(self.base_ang_vel, "ang_vel") * s["ang_vel"],
            noisy(transform_by_quat(self.projected_gravity, self.imu_quat), "gravity"),
            self.commands * cmd_scale,
            noisy(self.hip_pos, "hip_pos") * s["hip_pos"],
            noisy(self.hip_vel, "hip_vel") * s["hip_vel"],
            noisy(self.wheel_vel, "wheel_vel") * s["wheel_vel"],
            self.last_actions,
        ], dim=-1)
        priv = torch.cat([self.base_lin_vel * s["lin_vel"], (self.base_pos[:, 2:3] - self.base_z0) * 10.0,
                          self.dr_obs], dim=-1)
        return TensorDict({"policy": policy, "privileged": priv}, batch_size=[self.num_envs])

    # ------------------------------------------------------------------ reset
    def _resample_commands(self, mask):
        n = self.num_envs
        c = torch.stack([_rand(*self.cc["lin_vel_x"], (n,)), _rand(*self.cc["yaw_rate"], (n,))], dim=-1)
        c *= (torch.rand(n, device=gs.device) > self.cc["zero_prob"]).unsqueeze(-1)
        self.commands = torch.where(mask.unsqueeze(-1), c, self.commands)

    def _reset_idx(self, mask):
        if not mask.any():
            return
        n, ec = self.num_envs, self.ec
        qpos = self.init_qpos.expand(n, -1).clone()
        # hip をランダムにし、受動関節はループが閉じる値に置く
        hip = torch.clip(_rand(-ec["init_hip_noise"], ec["init_hip_noise"], (n, 2)), self.hip_lo, self.hip_hi)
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
                           _rand(-math.pi, math.pi, (n,))], dim=-1)
        quat = xyz_to_quat(rpy, rpy=True)
        qpos[:, 3:7] = quat
        # 車輪の一番低い所が床 + drop_margin に来るようにベースの高さを決める
        wz = torch.stack([transform_by_quat(w, quat)[:, 2] for w in wheel_rel], dim=-1)
        qpos[:, 2] = -(wz.min(-1).values - self.info.wheel_radius) + ec["drop_margin"]
        qpos[:, :2] = 0.0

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
        self._resample_commands(mask)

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
        # モータ
        ws = u(d["wheel_torque_scale"])
        kp, kd = u(d["hip_kp_scale"]), u(d["hip_kd_scale"])
        e.set_dofs_kp((kp * self.ec["hip_kp"])[idx].unsqueeze(-1).expand(-1, 2).contiguous(), self.hip_dofs, envs_idx=idx)
        e.set_dofs_kv((kd * self.ec["hip_kd"])[idx].unsqueeze(-1).expand(-1, 2).contiguous(), self.hip_dofs, envs_idx=idx)
        lat = torch.randint(d["latency_steps"][0], d["latency_steps"][1] + 1, (n,), device=gs.device)
        # IMU の取り付け誤差 (roll, pitch)
        tilt = (torch.rand((n, 3), dtype=gs.tc_float, device=gs.device) * 2 - 1) * d["imu_tilt"]
        tilt[:, 2] = 0.0
        iq = xyz_to_quat(tilt, rpy=True)

        m1 = mask.unsqueeze(-1)
        self.wheel_scale = torch.where(m1, ws.unsqueeze(-1), self.wheel_scale)
        self.latency = torch.where(mask, lat, self.latency)
        self.imu_quat = torch.where(m1, iq, self.imu_quat)
        c = lambda x, r: (x - (r[0] + r[1]) / 2) / ((r[1] - r[0]) / 2)  # [-1, 1] に
        obs = torch.stack([c(dm, d["base_mass_add"]), dc[:, 0] / w[0], dc[:, 1] / w[1], dc[:, 2] / w[2],
                           c(fr, d["friction"]), c(ws, d["wheel_torque_scale"]), c(kp, d["hip_kp_scale"]),
                           c(kd, d["hip_kd_scale"]), c(lat.to(gs.tc_float), d["latency_steps"])], dim=-1)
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

    def _reward_upright(self):
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=-1)

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=-1)

    def _reward_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_base_height(self):
        return torch.square(self.base_pos[:, 2] - self.base_z0)

    def _reward_hip_pos(self):
        return torch.sum(torch.square(self.hip_pos), dim=-1)

    def _reward_hip_sym(self):
        return torch.square(self.hip_pos[:, 0] - self.hip_pos[:, 1])

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.actions - self.last_actions), dim=-1)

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
