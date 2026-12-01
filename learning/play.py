"""学習済みポリシーを動かして録画する (learning/media/<exp>.mp4 に最新版だけ保存)。

  python learning/play.py --exp balance            # 録画 (決まった指令の列を流す)
  python learning/play.py --exp balance --viewer   # 画面で見る (Mac のみ)

results/<exp>/policy.pt と cfgs.yaml を使う。
"""
import argparse, json, sys, pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "tools"))
from twr.common import RESULTS, init_genesis, load_yaml  # noqa: E402

# 録画で流す指令: (開始時刻 s, vx m/s, yaw_rate rad/s, 表示名)
SCRIPT = [(0.0, 0.0, 0.0, "stand"), (2.0, 0.4, 0.0, "forward"), (5.0, 0.0, 0.0, "stop"),
          (7.0, 0.0, 1.5, "turn left"), (9.5, -0.3, 0.0, "backward"), (12.0, 0.3, -1.0, "arc right"),
          (14.5, 0.0, 0.0, "stop")]
DURATION = 16.0


def command_at(t):
    cur = SCRIPT[0]
    for s in SCRIPT:
        if t >= s[0]:
            cur = s
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="balance")
    ap.add_argument("--backend", default="cpu", choices=["auto", "gpu", "cpu"])
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()

    device = init_genesis(a.backend)
    import cv2, torch
    from twr.env import TwrEnv
    from media import save_video

    res = RESULTS / a.exp
    cfgs = load_yaml(res / "cfgs.yaml")
    summary = json.loads((res / "summary.json").read_text())
    cfgs["command"]["resampling_time_s"] = 1e9  # 指令は SCRIPT で与える
    cfgs["env"]["episode_length_s"] = DURATION + 5
    cfgs["env"]["init_tilt_noise"] = 0.0
    cfgs["env"]["init_hip_noise"] = 0.0
    cfgs["env"]["init_vel_noise"] = 0.0
    env = TwrEnv(1, cfgs, show_viewer=a.viewer, camera=not a.viewer)
    policy = torch.jit.load(str(res / "policy.pt"), map_location=str(device)).eval()

    obs = env.reset()
    fps, frames, falls = 30, [], 0
    every = max(1, round(1 / (fps * env.dt)))
    with torch.inference_mode():
        for i in range(int(DURATION / env.dt)):
            t = i * env.dt
            _, vx, wz, name = command_at(t)
            env.commands[:] = torch.tensor([vx, wz], device=env.device)
            obs, _, done, _ = env.step(policy(obs["policy"]))
            if done.any() and not env.extras["time_outs"].bool().any():
                falls += 1
            if not a.viewer and i % every == 0:
                img = np.ascontiguousarray(env.render_follow())
                txt = [f"t={t:4.1f}s  cmd: {name}  vx={vx:+.1f} wz={wz:+.1f}",
                       f"meas: vx={env.base_lin_vel[0, 0]:+.2f} wz={env.base_ang_vel[0, 2]:+.2f}  falls={falls}"]
                for k, s in enumerate(txt):
                    cv2.putText(img, s, (8, img.shape[0] - 30 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 255, 255), 1, cv2.LINE_AA)
                frames.append(img)
    if not a.viewer:
        save_video(a.exp, frames, fps,
                   {"policy_commit": summary["commit"], "iters": summary["iterations"], "model": pathlib.Path(cfgs["env"]["model"]).parent.name},
                   note=f"指令列を流した録画。転倒 {falls} 回。評価: 転倒率 {summary.get('fall_rate')}, "
                        f"速度誤差 {summary.get('lin_vel_abs_err')} m/s, 旋回誤差 {summary.get('yaw_rate_abs_err')} rad/s")


if __name__ == "__main__":
    main()
