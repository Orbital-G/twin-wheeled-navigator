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


class CourseDriver:
    """terrain の録画: twr/terrain.py の COURSE を人が操作するように走る (位置を見て指令を出す)。
    段に跳び乗る → 降りる → S 字 (傾いて曲がる) → 右の車輪だけ縁石 → 傾いて U ターン。"""

    def __init__(self, course):
        self.C = course
        self.phase, self.t0, self.jumped = "stand", 0.0, False

    def _hold_line(self, y, yaw, k=1.5):
        """y = 0 の線に戻る旋回の指令。"""
        return float(np.clip(3.0 * (-np.arctan(k * y) - yaw), -1.5, 1.5))

    def __call__(self, t, x, y, yaw, wheel_x):
        C, ph = self.C, self.phase
        jump = False
        if ph == "stand" and t > 1.5:
            ph = "approach"
        elif ph == "approach" and wheel_x > C["step_up"][0] - 0.10:
            ph, jump, self.t0 = "jump up", True, t
        elif ph == "jump up" and wheel_x > C["step_up"][0] + 0.15:
            ph = "on step"
        elif ph == "jump up" and t - self.t0 > 1.5:   # 乗れなかったら跳び直す
            jump, self.t0 = True, t
        elif ph == "on step" and wheel_x > C["step_up"][1]:
            ph = "step down"
        elif ph == "step down" and x > C["step_up"][1] + 0.4:
            ph, self.t0 = "S-curves (lean)", t
        elif ph == "S-curves (lean)" and t - self.t0 > 4.0:
            ph = "drive"
        elif ph == "drive" and wheel_x > C["curb"][0] - 0.3:
            ph = "one wheel on curb"
        elif ph == "one wheel on curb" and x > C["curb"][1] + 0.4:
            ph, self.t0 = "leaning U-turn", t
        elif ph == "leaning U-turn" and t - self.t0 > np.pi / 1.3:
            ph, self.t0 = "stop", t
        self.phase = ph
        if ph == "stand":
            return 0.0, 0.0, ph, jump
        if ph == "S-curves (lean)":
            return 0.45, 1.8 * np.cos(np.pi * (t - self.t0)), ph, jump
        if ph == "leaning U-turn":
            return 0.4, 1.3, ph, jump
        if ph == "stop":
            return 0.0, 0.0, ph, jump
        return (0.45 if ph == "drive" else 0.3), self._hold_line(y, yaw), ph, jump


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
    course = None
    if cfgs.get("terrain"):        # 地形のタスクは録画用のコースを走る
        from twr.terrain import COURSE
        cfgs["terrain"]["course"] = True
        cfgs["env"]["fixed_spawn"] = True
        course, duration = CourseDriver(COURSE), 30.0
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
            if course is not None:
                q = env.base_quat[0].cpu().numpy()
                yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
                bx, by = (float(v) for v in env.base_pos[0, :2])
                vx, wz, name, jmp = course(t, bx, by, yaw, float(env.wheel_pos[0, :, 0].max()))
                s = (t, vx, wz, name, None, jmp)
            env.cmd_target[:, 0] = vx     # 指令の変化の上限がある時は env がなだらかにする
            env.cmd_target[:, 1] = wz
            if env.cc.get("accel") is None:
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
                img = np.ascontiguousarray(env.render_follow(dist=1.3, elev_deg=28.0) if course else env.render_follow())
                txt = [f"t={t:4.1f}s  cmd: {name}  vx={vx:+.1f} wz={wz:+.1f}",
                       f"meas: vx={env.base_lin_vel[0, 0]:+.2f} wz={env.base_ang_vel[0, 2]:+.2f}  falls={falls}"]
                if course is not None:
                    g = env.projected_gravity[0]
                    txt.insert(1, f"roll {np.degrees(np.arcsin(float(g[1]))):+5.1f} deg (target "
                                  f"{np.degrees(np.arcsin(float(env.lean_target()[0]))):+5.1f})  "
                                  f"hip R/L {float(env.hip_pos[0, 0]):+.2f}/{float(env.hip_pos[0, 1]):+.2f}")
                if drive:
                    txt.insert(1, f"height cmd {float(env.h_target[0]):.3f} m  meas {float(env.ride_h[0]):.3f} m"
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
