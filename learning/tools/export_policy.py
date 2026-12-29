"""学習済みの方策を Raspberry Pi 用に書き出す (torch なしで動く numpy 形式)。

  python learning/tools/export_policy.py --exp balance_dr
  python learning/tools/export_policy.py --exp hurdle      # 上位の方策 (meta の kind が "nav")

learning/results/<exp>/policy.npz を作る。中身:
  重み (mlp の Linear 4 層), 観測の正規化 (平均と標準偏差), 活性化関数の名前,
  meta (JSON): 観測の並びとスケール, 行動のスケール, hip の PD, 関節の可動域, トルク上限, 制御周期。
Pi 側 (raspi/twinpi/policy.py) はこのファイルだけを読む。学習のコード (learning/twr) は要らない。
train.py は学習の最後にこれを自動で呼ぶ。
"""
from __future__ import annotations

import argparse, json, pathlib, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from twr.common import RESULTS, load_yaml  # noqa: E402
from twr.robot import ROOT, load_info  # noqa: E402

# 観測の並び (learning/twr/env.py の get_observations と同じ順)。名前, 長さ, スケールのキー, ノイズのキー
OBS_LAYOUT = [
    ("ang_vel", 3, "ang_vel"),        # 胴体の角速度 (胴体座標, rad/s)
    ("gravity", 3, None),             # 重力の向き (胴体座標, 単位ベクトル)
    ("commands", None, None),         # [vx m/s, yaw rate rad/s, (車高 m), (ジャンプの合図 1→0)]。(指令 - offset) * scale
    ("hip_pos", 2, "hip_pos"),        # [R, L] rad
    ("hip_vel", 2, "hip_vel"),        # [R, L] rad/s
    ("wheel_vel", 2, "wheel_vel"),    # [R, L] rad/s
    ("last_actions", 4, None),        # 前回の方策の出力 (クリップ後, [-1, 1])
]


def export(exp: str) -> pathlib.Path:
    import torch
    res = RESULTS / exp
    cfgs = load_yaml(res / "cfgs.yaml")
    ck = torch.load(res / "model.pt", map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    act = cfgs["train"]["actor"]["activation"]
    eps = 1e-2  # rsl_rl EmpiricalNormalization の既定 (x - mean) / (std + eps)
    arrays = {
        "norm_mean": sd["obs_normalizer._mean"].numpy().reshape(-1).astype(np.float32),
        "norm_std": sd["obs_normalizer._std"].numpy().reshape(-1).astype(np.float32),
    }
    for i, l in enumerate(layers):
        arrays[f"w{i}"] = sd[f"mlp.{l}.weight"].numpy().astype(np.float32)
        arrays[f"b{i}"] = sd[f"mlp.{l}.bias"].numpy().astype(np.float32)

    info = load_info(ROOT / cfgs["env"]["model"])
    ec, oc = cfgs["env"], cfgs["obs"]
    s = oc["scales"]
    cc = cfgs["command"]
    cmd_names = ["vx", "wz"] + [k for k in ("height", "jump") if cc.get(k)]
    off = {"vx": 0.0, "wz": 0.0, "height": float(info.base_init_pos[2]), "jump": 0.0}
    sc = {"vx": s["lin_vel"], "wz": s["yaw_rate"], "height": s.get("height", 10.0), "jump": 1.0}
    scales = {"ang_vel": s["ang_vel"], "gravity": 1.0, "commands": [sc[k] for k in cmd_names],
              "hip_pos": s["hip_pos"], "hip_vel": s["hip_vel"], "wheel_vel": s["wheel_vel"], "last_actions": 1.0}
    meta = {
        "exp": exp,
        "n_layers": len(layers),
        "activation": act,
        "norm_eps": eps,
        "obs_layout": [[n, k if k is not None else len(cmd_names)] for n, k, _ in OBS_LAYOUT],
        "task": cfgs.get("task", "balance"),
        "command_names": cmd_names,
        "command_offset": [off[k] for k in cmd_names],
        "nominal_height": float(info.base_init_pos[2]),
        "height_range": cc["height"]["range"] if cc.get("height") else None,
        "jump_window_s": cc["jump"]["window_s"] if cc.get("jump") else None,
        "jump_min_gap_s": cc["jump"]["min_gap_s"] if cc.get("jump") else None,
        "obs_scales": scales,
        "num_obs": int(arrays["norm_mean"].shape[0]),
        "num_actions": int(arrays[f"w{len(layers) - 1}"].shape[0]),
        "action_order": ["hip_R", "hip_L", "wheel_R", "wheel_L"],
        "control_dt": ec["control_dt"],
        "knee_spring": bool(ec.get("knee_spring", True)),   # False: 膝のばねを外した機体で学習した
        "hip_action_scale": ec["hip_action_scale"],
        "hip_action_offset": ec.get("hip_action_offset", 0.0),
        "hip_kp": ec["hip_kp"],
        "hip_kd": ec["hip_kd"],
        "hip_range": info.hip_range.tolist(),
        "hip_torque_limit": list(map(float, info.hip_torque_limit)),
        "wheel_torque_limit": list(map(float, info.wheel_torque_limit)),
        "wheel_radius": info.wheel_radius,
        "max_tilt": ec["max_tilt"],
        "command_ranges": {"lin_vel_x": cfgs["command"]["lin_vel_x"], "yaw_rate": cfgs["command"]["yaw_rate"]},
        "command_accel": cfgs["command"].get("accel"),   # 学習の時の指令の変化の上限 [vx, wz] (None = 段)
        "model": cfgs["env"]["model"],
        "domain_rand": cfgs.get("domain_rand", {"enabled": False}),
    }
    assert meta["num_obs"] == sum(k for _, k in meta["obs_layout"]), "観測の長さが env と合わない"
    out = res / "policy.npz"
    np.savez(out, meta=np.array(json.dumps(meta)), **arrays)

    # TorchScript と一致するか確かめる
    import sys as _s
    _s.path.insert(0, str(ROOT / "raspi"))
    from twinpi.policy import NumpyPolicy
    pol = NumpyPolicy(out)
    ts = torch.jit.load(str(res / "policy.pt"), map_location="cpu").eval()
    # 学習で見た範囲の観測 (正規化の平均 ± 標準偏差)。範囲外の乱数だと中間の値が数百になり float32 の丸めが目立つ
    x = (arrays["norm_mean"] + arrays["norm_std"] * np.random.default_rng(0).normal(size=(256, meta["num_obs"])))
    x = x.astype(np.float32)
    with torch.inference_mode():
        ref = ts(torch.from_numpy(x)).numpy()
    got = np.stack([pol(xi) for xi in x])
    # 実際に使うのは ±1 に切った行動。1e-3 は hip の目標で 0.6 mrad
    err = float(np.abs(np.clip(ref, -1, 1) - np.clip(got, -1, 1)).max())
    assert err < 1e-3, f"numpy と TorchScript の行動が違う (最大差 {err})"
    print(f"exported {out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} kB), max action diff vs TorchScript {err:.1e}")
    return out


# 上位の方策 (task hurdle, learning/twr/nav.py の get_observations と同じ順)。名前, 長さ
NAV_OBS_LAYOUT = [
    ("gate_xy", 2),        # 目標の関門 (レーンの真ん中) のロボットから見た x, y (m, ±4 で切る)。見たことが無ければ 0
    ("gate_yaw", 1),       # レーンの向き - ロボットの向き (rad)。見たことが無ければ 0
    ("age", 1),            # タグを最後に見てからの時間 / 2 s (1 で切る)
    ("seen", 1),           # この関門のタグを一度でも見たか
    ("detected", 1),       # 今の周期に見えたか
    ("kind", 3),           # 関門の種類 one-hot [ハードル, 坂, ジャンプ]
    ("gate_h", 1),         # ハードル: (バーの下の端 - 立ち姿勢の頭) * 10, 坂と角材: 高さ * 20
    ("vx", 1),             # 胴体の前後の速さ (m/s) * 2
    ("wz", 1),             # 旋回の角速度 (rad/s) * 0.5
    ("ride_h", 1),         # (車高 - 立ち姿勢の車高) * 10
    ("gravity_xy", 2),     # 重力の向きの x, y (胴体座標)
    ("jump", 1),           # 下位へのジャンプの合図 (1 → 0)
    ("last_actions", 4),   # 前回の上位の行動
]


def export_nav(exp: str = "hurdle") -> pathlib.Path:
    """上位の方策を Pi 用に書き出す。meta に 行動 → 下位の指令 の換算, 関門の観測の作り方, 脚の表 (車高と速さの計算用) を入れる。"""
    import torch
    from twr.nav import GATES, KIND, robot_points
    from twr.robot import loop_table
    res = RESULTS / exp
    cfgs = load_yaml(res / "cfgs.yaml")
    nc = cfgs["nav"]
    low = nc["low_level"]
    lc = load_yaml(RESULTS / low / "cfgs.yaml")
    ck = torch.load(res / "model.pt", map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    arrays = {"norm_mean": sd["obs_normalizer._mean"].numpy().reshape(-1).astype(np.float32),
              "norm_std": sd["obs_normalizer._std"].numpy().reshape(-1).astype(np.float32)}
    for i, l in enumerate(layers):
        arrays[f"w{i}"] = sd[f"mlp.{l}.weight"].numpy().astype(np.float32)
        arrays[f"b{i}"] = sd[f"mlp.{l}.bias"].numpy().astype(np.float32)
    model = ROOT / lc["env"]["model"]
    info = load_info(model)
    h_nom = float(info.base_init_pos[2])
    _, top_z, half_w = robot_points(model)
    tab = loop_table(model)
    import mujoco
    mm = mujoco.MjModel.from_xml_path(str(model))
    dd = mujoco.MjData(mm)
    mujoco.mj_forward(mm, dd)
    Rb = dd.xmat[mm.body("base").id].reshape(3, 3)
    wheel_axis = [(Rb.T @ dd.xaxis[mm.joint(f"wheel_{s_}").id]).tolist() for s_ in "RL"]   # 胴体座標 (立ち姿勢)
    meta = {
        "exp": exp,
        "kind": "nav",
        "low_level": low,
        "n_layers": len(layers),
        "activation": cfgs["train"]["actor"]["activation"],
        "norm_eps": 1e-2,
        "obs_layout": [[n, k] for n, k in NAV_OBS_LAYOUT],
        "num_obs": int(arrays["norm_mean"].shape[0]),
        "num_actions": int(arrays[f"w{len(layers) - 1}"].shape[0]),
        "decimation": int(nc["decimation"]),
        "action": {"vx": nc["action"]["vx"], "wz": nc["action"]["wz"],
                   "height": [float(x) for x in lc["command"]["height"]["range"]], "jump_threshold": 0.0},
        "gates": list(GATES),
        "gate_kind_index": [int(k) for k in KIND],
        "nominal_height": h_nom,
        "head_height": h_nom + top_z,      # 立ち姿勢の頭の高さ (床から)
        "half_width": half_w,
        "camera": nc["camera"],
        "wheel_radius": info.wheel_radius,
        "wheel_axis": wheel_axis,           # 車輪の関節の軸 (胴体座標)。前に転がる時の車輪の角速度の向きを決める
        "leg_table": {"hip": tab["hip"].tolist(), "wheel_R": tab["R"]["wheel"].tolist(),
                      "wheel_L": tab["L"]["wheel"].tolist()},   # hip 角 → 車輪の中心 (胴体座標 m)
        "model": lc["env"]["model"],
    }
    assert meta["num_obs"] == sum(k for _, k in NAV_OBS_LAYOUT), "上位の観測の長さが nav.py と合わない"
    out = res / "policy.npz"
    np.savez(out, meta=np.array(json.dumps(meta)), **arrays)
    import sys as _s
    _s.path.insert(0, str(ROOT / "raspi"))
    from twinpi.policy import NumpyPolicy
    pol = NumpyPolicy(out)
    ts = torch.jit.load(str(res / "policy.pt"), map_location="cpu").eval()
    x = (arrays["norm_mean"] + arrays["norm_std"] * np.random.default_rng(0).normal(size=(256, meta["num_obs"])))
    x = x.astype(np.float32)
    with torch.inference_mode():
        ref = ts(torch.from_numpy(x)).numpy()
    got = np.stack([pol(xi) for xi in x])
    err = float(np.abs(np.clip(ref, -1, 1) - np.clip(got, -1, 1)).max())
    assert err < 1e-3, f"numpy と TorchScript の行動が違う (最大差 {err})"
    print(f"exported {out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} kB), max action diff vs TorchScript {err:.1e}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="balance_dr")
    a = ap.parse_args()
    cf = load_yaml(RESULTS / a.exp / "cfgs.yaml")
    export_nav(a.exp) if cf.get("task") == "hurdle" else export(a.exp)
