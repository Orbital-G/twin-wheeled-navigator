"""学習側 (learning/) と Pi 側 (raspi/) が同じ計算をしているかのテスト (Mac。torch と genesis が要る)。"""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "raspi"))
sys.path.insert(0, str(ROOT / "learning"))
from twinpi.config import load_config, policy_path  # noqa: E402
from twinpi.obs import ObsBuilder, RobotState  # noqa: E402
from twinpi.policy import NumpyPolicy  # noqa: E402


def test_numpy_policy_matches_torchscript():
    torch = pytest.importorskip("torch")
    cfg = load_config()
    pol = NumpyPolicy(policy_path(cfg))
    ts = torch.jit.load(str(policy_path(cfg).with_name("policy.pt")), map_location="cpu").eval()
    z = np.load(policy_path(cfg))
    x = (z["norm_mean"] + z["norm_std"] * np.random.default_rng(3).normal(size=(64, pol.num_obs))).astype(np.float32)
    with torch.inference_mode():
        ref = ts(torch.from_numpy(x)).numpy()
    got = np.stack([pol(v) for v in x])
    assert np.abs(np.clip(ref, -1, 1) - np.clip(got, -1, 1)).max() < 1e-3   # 使うのは ±1 に切った行動


def test_obs_matches_genesis_env():
    """Genesis の環境が作る観測と, 同じ物理量から Pi の ObsBuilder が作る観測が一致する (並び・スケール)。"""
    pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    from twr.common import init_genesis, load_yaml
    init_genesis("cpu")
    from twr.env import TwrEnv
    cfg = load_config()
    pol = NumpyPolicy(policy_path(cfg))
    cfgs = load_yaml(policy_path(cfg).with_name("cfgs.yaml"))
    cfgs["obs"]["add_noise"] = False
    cfgs.setdefault("domain_rand", {})["enabled"] = False  # IMU の傾きの乱数を入れない
    env = TwrEnv(2, cfgs)
    ob = ObsBuilder(pol.meta)
    obs = env.reset()
    rng = np.random.default_rng(0)
    with torch.inference_mode():
        for _ in range(20):
            obs, _, _, _ = env.step(torch.as_tensor(rng.uniform(-1, 1, (2, 4)), dtype=torch.float32))
    for i in range(2):
        st = RobotState(ang_vel=env.base_ang_vel[i].numpy(), gravity=env.projected_gravity[i].numpy(),
                        hip_pos=env.hip_pos[i].numpy(), hip_vel=env.hip_vel[i].numpy(),
                        wheel_vel=env.wheel_vel[i].numpy())
        mine = ob(st, env.commands[i].numpy() - np.array(pol.meta["command_offset"]), env.last_actions[i].numpy())
        assert np.allclose(mine, obs["policy"][i].numpy(), atol=1e-5), (mine, obs["policy"][i].numpy())
