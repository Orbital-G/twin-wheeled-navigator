"""学習済みポリシーの評価 (決定的な行動, 観測ノイズあり)。結果は summary.json に入れる。"""
from __future__ import annotations

import torch


@torch.inference_mode()
def evaluate(env, policy, seconds=10.0):
    """全 env を一斉に reset し、seconds 秒走らせて指標を返す。"""
    n = env.num_envs
    obs = env.reset()
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    lin_err = yaw_err = h_err = 0.0
    steps = int(seconds / env.dt)
    js0 = dict(env.jump_stats)
    for _ in range(steps):
        obs, _, done, _ = env.step(policy(obs["policy"]))
        fell |= done & ~env.extras["time_outs"].bool()
        alive = ~fell
        lin_err += float((torch.abs(env.commands[:, 0] - env.base_lin_vel[:, 0]) * alive).sum() / alive.sum().clamp(min=1))
        yaw_err += float((torch.abs(env.commands[:, 1] - env.base_ang_vel[:, 2]) * alive).sum() / alive.sum().clamp(min=1))
        ok = alive & ~env.jumping
        h_err += float((torch.abs(env.h_target - env.base_pos[:, 2]) * ok).sum() / ok.sum().clamp(min=1))
    out = {}
    if "height" in env.cmd_names:
        out["height_abs_err"] = round(h_err / steps, 4)
    if "jump" in env.cmd_names:
        nj = env.jump_stats["n"] - js0["n"]
        out["jumps"] = nj
        out["jump_air_rate"] = round((env.jump_stats["air"] - js0["air"]) / max(nj, 1), 3)
        out["jump_clear_cm"] = round(100 * (env.jump_stats["gain_sum"] - js0["gain_sum"]) / max(nj, 1), 2)
    return {
        **out,
        "eval_seconds": seconds,
        "eval_envs": n,
        "fall_rate": round(float(fell.float().mean()), 4),
        "lin_vel_abs_err": round(lin_err / steps, 4),
        "yaw_rate_abs_err": round(yaw_err / steps, 4),
    }
