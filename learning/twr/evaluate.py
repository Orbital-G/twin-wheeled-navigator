"""学習済みポリシーの評価 (決定的な行動, 観測ノイズあり)。結果は summary.json に入れる。"""
from __future__ import annotations

import torch


@torch.inference_mode()
def evaluate(env, policy, seconds=10.0):
    """全 env を一斉に reset し、seconds 秒走らせて指標を返す。"""
    n = env.num_envs
    obs = env.reset()
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    lin_err = yaw_err = 0.0
    steps = int(seconds / env.dt)
    for _ in range(steps):
        obs, _, done, _ = env.step(policy(obs["policy"]))
        fell |= done & ~env.extras["time_outs"].bool()
        alive = ~fell
        lin_err += float((torch.abs(env.commands[:, 0] - env.base_lin_vel[:, 0]) * alive).sum() / alive.sum().clamp(min=1))
        yaw_err += float((torch.abs(env.commands[:, 1] - env.base_ang_vel[:, 2]) * alive).sum() / alive.sum().clamp(min=1))
    return {
        "eval_seconds": seconds,
        "eval_envs": n,
        "fall_rate": round(float(fell.float().mean()), 4),
        "lin_vel_abs_err": round(lin_err / steps, 4),
        "yaw_rate_abs_err": round(yaw_err / steps, 4),
    }
