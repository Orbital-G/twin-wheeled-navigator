"""既定の設定。物理パラメータ (質量・寸法・トルク上限) はここに書かない (MJCF から読む)。

ここにあるのは「タスクと学習の設計」に関する値だけ。
"""
import copy

ENV = {
    "model": "hardware/v0.10/nospring/twin_wheeled_navigater.xml",  # リポジトリルートからの相対パス
    # 制御周期 100 Hz。物理は substeps で細かく刻む (ループ拘束の時定数は 2*substep_dt に引き上げられる)
    "control_dt": 0.01,
    "substeps": 4,
    "episode_length_s": 20.0,
    "simulate_action_latency": True,  # 1 制御周期の遅れ
    # 行動 (4): [hip_R, hip_L, wheel_R, wheel_L] ∈ [-1, 1]
    #   hip  : 位置目標 = 既定角 (0 = 立ち姿勢) + a * hip_action_scale  → PD (トルクは MJCF の ctrlrange で制限)
    #   wheel: トルク = a * MJCF の ctrlrange
    "hip_action_scale": 0.5,  # rad
    "hip_kp": 8.0,            # N·m/rad
    "hip_kd": 0.3,            # N·m·s/rad
    # 終了条件
    "max_tilt": 0.8,          # rad (胴体の傾き)
    "min_base_height": 0.07,  # m
    # リセット時のばらつき
    "init_hip_noise": 0.15,   # rad
    "init_tilt_noise": 0.15,  # rad (pitch, roll)
    "init_vel_noise": 0.2,    # m/s, rad/s
    "drop_margin": 0.003,     # m (車輪を床からこれだけ浮かせて置く)
}

OBS = {
    "scales": {"ang_vel": 0.25, "hip_pos": 1.0, "hip_vel": 0.05, "wheel_vel": 0.05,
               "lin_vel": 2.0, "yaw_rate": 0.25},
    # 一様ノイズの幅 (スケール前の物理量)
    "noise": {"ang_vel": 0.1, "gravity": 0.03, "hip_pos": 0.01, "hip_vel": 0.3, "wheel_vel": 0.5},
    "add_noise": True,
}

COMMAND = {
    "resampling_time_s": 4.0,
    "lin_vel_x": [-0.6, 0.6],   # m/s
    "yaw_rate": [-2.0, 2.0],    # rad/s
    "zero_prob": 0.15,          # 止まれの指令の割合
}

REWARD = {
    "tracking_sigma": 0.1,
    "scales": {  # 各項に control_dt を掛けて使う
        "tracking_lin_vel": 1.5,
        "tracking_yaw_rate": 0.8,
        "upright": -2.0,
        "ang_vel_xy": -0.05,
        "lin_vel_z": -1.0,
        "base_height": -30.0,
        "hip_pos": -0.5,
        "hip_sym": -0.5,
        "action_rate": -0.01,
        "wheel_torque": -0.02,
        "termination": -200.0,
    },
}

TRAIN = {
    "algorithm": {
        "class_name": "PPO",
        "clip_param": 0.2,
        "desired_kl": 0.01,
        "entropy_coef": 0.005,
        "gamma": 0.99,
        "lam": 0.95,
        "learning_rate": 0.001,
        "max_grad_norm": 1.0,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "schedule": "adaptive",
        "use_clipped_value_loss": True,
        "value_loss_coef": 1.0,
    },
    "actor": {
        "class_name": "MLPModel",
        "hidden_dims": [256, 128, 64],
        "activation": "elu",
        "obs_normalization": True,
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
    },
    "critic": {
        "class_name": "MLPModel",
        "hidden_dims": [256, 128, 64],
        "activation": "elu",
        "obs_normalization": True,
    },
    "obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]},
    "num_steps_per_env": 24,
    "save_interval": 100,
    "logger": "tensorboard",
}


def default_cfgs():
    return copy.deepcopy({"env": ENV, "obs": OBS, "command": COMMAND, "reward": REWARD, "train": TRAIN})
