"""上位の方策 (results/<exp>) で本来のコースを 1 本走らせて録画する。ハードル・坂・角材の位置とタグは画像に描き込む
(ハードルは学習でも仮想なので画面にだけ出す)。

  python learning/tools/play_hurdle.py --exp hurdle --seed 3
"""
from __future__ import annotations

import argparse, json, math, pathlib, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twr.common import RESULTS, init_genesis, load_yaml  # noqa: E402

KIND = ("hurdle 1", "hurdle 2", "slope", "jump", "goal")


class Projector:
    """Genesis のカメラ (pos, lookat, 縦の fov) で世界の点を画素に。"""

    def __init__(self, w, h, fov_deg):
        self.w, self.h = w, h
        self.f = (h / 2) / math.tan(math.radians(fov_deg) / 2)

    def set(self, pos, lookat):
        self.pos = np.asarray(pos, float)
        fwd = np.asarray(lookat, float) - self.pos
        self.fwd = fwd / np.linalg.norm(fwd)
        r = np.cross(self.fwd, [0, 0, 1.0])
        self.right = r / np.linalg.norm(r)
        self.up = np.cross(self.right, self.fwd)

    def __call__(self, p):
        d = np.asarray(p, float) - self.pos
        z = d @ self.fwd
        if z < 0.05:
            return None
        return (int(self.w / 2 + self.f * (d @ self.right) / z), int(self.h / 2 - self.f * (d @ self.up) / z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="hurdle")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--backend", default="auto", choices=["auto", "gpu", "cpu"])
    a = ap.parse_args()
    device = init_genesis(a.backend, a.seed)
    import cv2, torch
    from twr.nav import NavEnv
    from media import save_video

    res = RESULTS / a.exp
    cfgs = load_yaml(res / "cfgs.yaml")
    summary = json.loads((res / "summary.json").read_text())
    cfgs["nav"]["curriculum"] = None          # 本来のコース (低いバー, 狭い柱)
    env = NavEnv(1, cfgs, camera=True)
    L = env.low
    policy = torch.jit.load(str(res / "policy.pt"), map_location=str(device)).eval()
    proj = Projector(*L.cam.res, L.cam.fov)
    obs = env.reset()

    frames, k = [], [0]
    rec = {"t": 0.0, "act": np.zeros(3), "outcome": ""}

    def draw():
        k[0] += 1
        if k[0] % 3:
            return
        p = L.base_pos[0].cpu().numpy()
        e, az, dist = math.radians(18.0), math.radians(-72.0), 1.5
        look = np.array([p[0] + 0.25, p[1], 0.12])
        pos = look + dist * np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
        L.cam.set_pose(pos=pos, lookat=look)
        proj.set(pos, look)
        img = np.ascontiguousarray(L.cam.render()[0])
        yc = float(env.lane_yc[0])
        tgt = int(env.target[0])
        for g in range(env.ng):
            gx, gh = float(env.gate_x[0, g]), float(env.gate_h[0, g])
            col = (90, 200, 90) if g < tgt else ((255, 170, 40) if g == tgt else (200, 200, 200))
            if g < 2:     # ハードル: 柱 2 本とバー
                hw = float(env.bar_w[0, g]) / 2
                pts = [proj((gx, yc + s * hw, z)) for s in (-1, 1) for z in (0.0, gh)]
                if all(q is not None for q in pts):
                    cv2.line(img, pts[0], pts[1], col, 2, cv2.LINE_AA)
                    cv2.line(img, pts[2], pts[3], col, 2, cv2.LINE_AA)
                    cv2.line(img, pts[1], pts[3], col, 4, cv2.LINE_AA)
            tag = env.tag_xyz[0, g].cpu().numpy()
            q = proj(tag)
            if q is not None:   # タグ (10 cm 角) とその柱
                s = max(3, int(proj.f * 0.05 / max(0.1, (tag - proj.pos) @ proj.fwd)))
                b = proj((tag[0], tag[1], 0.0))
                if b is not None:
                    cv2.line(img, b, q, (120, 120, 120), 1, cv2.LINE_AA)
                cv2.rectangle(img, (q[0] - s, q[1] - s), (q[0] + s, q[1] + s), (30, 30, 30), -1)
                cv2.rectangle(img, (q[0] - s // 2, q[1] - s // 2), (q[0] + s // 2, q[1] + s // 2), (240, 240, 240), -1)
                if g == tgt and env.seen[0] > 0:
                    cv2.rectangle(img, (q[0] - s - 3, q[1] - s - 3), (q[0] + s + 3, q[1] + s + 3), (40, 220, 255), 2)
        act = rec["act"]
        from genesis.utils.geom import transform_by_quat
        pw = transform_by_quat(env.pts, L.base_quat[0].expand(len(env.pts), -1)) + L.base_pos[0]
        head = float(pw[:, 2].max())   # 当たり判定の点の一番高い所 (頭)
        txt = [f"t={rec['t']:4.1f}s  next: {KIND[min(tgt, 4)]}" + (f"  bar {100 * float(env.gate_h[0, tgt]):.0f} cm" if tgt < 2 else ""),
               f"vx {act[0]:+.2f} wz {act[1]:+.2f}  h {100 * float(L.ride_h[0]):.1f}/{100 * float(L.h_target[0]):.1f} cm  head {100 * head:.1f} cm"
               + ("  JUMP" if L.jumping[0] else "") + ("  tag seen" if env.seen[0] > 0 else ""),
               rec["outcome"]]
        for i, s in enumerate(t for t in txt if t):
            cv2.putText(img, s, (8, img.shape[0] - 48 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(img)

    env.on_low_step = draw
    with torch.inference_mode():
        for i in range(int(env.max_episode_length)):
            rec["t"] = i * env.dt
            act = policy(obs["policy"])
            rec["act"] = env.cmd[0].cpu().numpy()
            obs, _, done, _ = env.step(act)
            o = env.last_outcome
            if bool(o["done"][0]):
                name = next(n for n in ("success", "hit", "out", "fall", "timeout") if bool(o[n][0]))
                rec["outcome"] = f"result: {name}  gates {int(o['gates'][0])}/4"
                for _ in range(30):
                    frames.append(frames[-1].copy())
                break
    print(rec["outcome"], len(frames), "frames")
    fps = round(1 / (L.dt * 3))
    for f in frames[-30:]:
        cv2.putText(f, rec["outcome"], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    save_video(a.exp, frames, fps, {"policy_commit": summary["commit"], "iters": summary["iterations"], "low": cfgs["nav"]["low_level"],
                                    "seed": a.seed},
               note=f"上位の方策で本来のコース (ハードル 2 つ → 坂 → 角材のジャンプ) を 1 本。ハードル・タグは画面に描き込んだもの。"
                    f"{rec['outcome']}。評価 ({summary.get('eval_envs')} 本): 全部越えた {summary.get('eval_success')}, "
                    f"当たり {summary.get('eval_hit')}, 転倒 {summary.get('eval_fall')}")


if __name__ == "__main__":
    main()
