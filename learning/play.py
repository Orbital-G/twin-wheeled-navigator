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

# drive (車高とジャンプあり): (開始時刻 s, vx, yaw_rate, 表示名, 車高 m, ジャンプ)。車高 None は立ち姿勢の高さ
SCRIPT_DRIVE = [(0.0, 0.0, 0.0, "stand", None, False), (2.0, 0.3, 0.0, "forward", None, False),
                (4.0, 0.3, -1.0, "steer right", None, False), (6.0, 0.0, 0.0, "crouch", 0.14, False),
                (8.0, 0.0, 0.0, "stretch", 0.19, False), (10.0, 0.0, 0.0, "stand", None, False),
                (11.0, 0.0, 0.0, "jump", None, True), (13.0, 0.3, 0.0, "forward", None, False),
                (14.0, 0.3, 0.0, "jump while moving", None, True), (16.0, -0.3, 1.0, "back + turn", 0.15, False),
                (18.5, 0.0, 0.0, "jump", None, True), (20.5, 0.0, 0.0, "stop", None, False)]
DURATION_DRIVE = 22.0


def command_at(script, t):
    cur = script[0]
    for s in script:
        if t >= s[0]:
            cur = s
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="balance_dr")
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
    drive = bool(cfgs["command"].get("jump"))
    script, duration = (SCRIPT_DRIVE, DURATION_DRIVE) if drive else (SCRIPT, DURATION)
    if drive:
        cfgs["command"]["jump"]["interval_s"] = 1e9  # 勝手に跳ばない (台本の時だけ)
    cfgs["env"]["episode_length_s"] = duration + 5
    cfgs["env"]["init_tilt_noise"] = 0.0
    cfgs["env"]["init_hip_noise"] = 0.0
    cfgs["env"]["init_vel_noise"] = 0.0
    env = TwrEnv(1, cfgs, show_viewer=a.viewer, camera=not a.viewer)
    policy = torch.jit.load(str(res / "policy.pt"), map_location=str(device)).eval()

    obs = env.reset()
    fps, frames, falls = 30, [], 0
    every = max(1, round(1 / (fps * env.dt)))
    started, air_s, peak = set(), 0.0, {}
    with torch.inference_mode():
        for i in range(int(duration / env.dt)):
            t = i * env.dt
            s = command_at(script, t)
            vx, wz, name = s[1], s[2], s[3]
            env.commands[:, 0] = vx
            env.commands[:, 1] = wz
            if drive:
                env.commands[:, env.cmd_names.index("height")] = s[4] or env.base_z0
                if s[5] and s[0] not in started:          # 台本のジャンプの合図 (1 回だけ)
                    started.add(s[0])
                    env.jump_elapsed[:] = 0.0
                    env.jump_landed[:] = False
                    peak[s[0]] = 0.0
            obs, _, done, _ = env.step(policy(obs["policy"]))
            if drive and env.jumping[0]:
                air_s += float(env.in_air[0]) * env.dt
                k = max(started)
                peak[k] = max(peak[k], float(env.wheel_clear[0]))
            if done.any() and not env.extras["time_outs"].bool().any():
                falls += 1
            if not a.viewer and i % every == 0:
                img = np.ascontiguousarray(env.render_follow())
                txt = [f"t={t:4.1f}s  cmd: {name}  vx={vx:+.1f} wz={wz:+.1f}",
                       f"meas: vx={env.base_lin_vel[0, 0]:+.2f} wz={env.base_ang_vel[0, 2]:+.2f}  falls={falls}"]
                if drive:
                    txt.insert(1, f"height cmd {float(env.h_target[0]):.3f} m  meas {float(env.base_pos[0, 2]):.3f} m"
                                  + ("  JUMP" if env.jumping[0] else "") + ("  AIR" if env.in_air[0] else ""))
                for k, s in enumerate(txt):
                    cv2.putText(img, s, (8, img.shape[0] - 12 - 18 * (len(txt) - 1) + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 255, 255), 1, cv2.LINE_AA)
                frames.append(img)
    if not a.viewer:
        save_video(a.exp, frames, fps,
                   {"policy_commit": summary["commit"], "iters": summary["iterations"], "model": pathlib.Path(cfgs["env"]["model"]).stem},
                   note=f"指令列を流した録画。転倒 {falls} 回。評価: 転倒率 {summary.get('fall_rate')}, "
                        f"速度誤差 {summary.get('lin_vel_abs_err')} m/s, 旋回誤差 {summary.get('yaw_rate_abs_err')} rad/s"
                        + (f", 車高誤差 {summary.get('height_abs_err')} m。録画のジャンプ {len(peak)} 回: 車輪の浮き "
                           + ", ".join(f"{100 * v:.1f}" for v in peak.values()) + f" cm, 滞空の合計 {air_s:.2f} s"
                           if drive else ""))
    if drive:
        print("jumps (wheel clearance cm):", [round(100 * v, 1) for v in peak.values()], "air total", round(air_s, 2), "s")


if __name__ == "__main__":
    main()
