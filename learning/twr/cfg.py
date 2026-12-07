"""既定の設定。物理パラメータ (質量・寸法・トルク上限) はここに書かない (MJCF から読む)。

ここにあるのは「タスクと学習の設計」に関する値だけ。
"""
import copy

ENV = {
    "model": "hardware/model/twin.xml",  # リポジトリルートからの相対パス
    # 制御周期 100 Hz。物理は substeps で細かく刻む (ループ拘束の時定数は 2*substep_dt に引き上げられる)
    "control_dt": 0.01,
    "substeps": 4,            # 物理の刻み = control_dt / substeps (膝のばねの力は刻みごとに計算し直す)
    "episode_length_s": 20.0,
    "simulate_action_latency": True,  # 1 制御周期の遅れ (domain_rand が有効なら latency_steps が優先)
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

# ドメインランダム化と外乱 (実機との差を吸収する)。値はリセットのたびに env ごとに引き直す
DOMAIN_RAND = {
    "enabled": True,
    "base_mass_add": [-0.15, 0.25],     # kg (胴体に足す。慣性も同じ比で)
    "base_com_shift": [0.010, 0.006, 0.010],  # m (x, y, z の ± 幅)
    "friction": [0.4, 1.25],             # 車輪と床の摩擦係数 (MJCF は 1.0)
    "wheel_torque_scale": [0.75, 1.25],  # 車輪トルクの効き (トルク定数の誤差)
    "hip_kp_scale": [0.8, 1.2],
    "hip_kd_scale": [0.7, 1.3],
    "latency_steps": [0, 2],             # 行動の遅れ (制御周期の数, 両端を含む)
    "imu_tilt": 0.035,                   # rad (IMU の取り付け誤差 ±2 deg, 重力方向の観測にだけ効く)
    "knee_spring_scale": [0.85, 1.15],   # 膝のばねの力の比 (ばね定数と初張力はカタログ値, 紐の張りにも個体差)
    # 外乱: 平均 push_interval_s 秒に 1 回, 胴体の速度を突然変える
    "push_interval_s": 4.0,
    "push_lin_vel": 0.5,                 # m/s (水平, ±)
    "push_ang_vel": 1.5,                 # rad/s (roll, pitch, yaw, ±)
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


# タスク drive: balance に車高とジャンプの指令を足したもの (DualSense で操作する用)
DRIVE = {
    "env": {
        # hip の行動を可動域全体に広げる: 目標 = offset + a * scale。"auto" は可動域の真ん中と半分の幅 (env がモデルから決める)
        "hip_action_offset": "auto",
        "hip_action_scale": "auto",
        # 跳ぶには脚を速く伸ばす。kd 0.3 だと 15 rad/s で 4.5 N·m のブレーキになり跳べない (MuJoCo で車輪が 4 mm しか浮かない)。
        # kp 20 / kd 0.1 なら 1.2 N·m のままで車輪が約 37 mm, 0.2 s 浮く (learning/tools/check_jump.py)
        "hip_kp": 20.0,
        "hip_kd": 0.1,
    },
    "command": {
        # 胴体の高さの目標 m。"auto" は脚を縮め切った高さと伸ばし切った高さから margin だけ内側 (env がモデルから決める)。
        # v0.15: 届く範囲 0.107〜0.203 → 0.115〜0.195。立ち姿勢は 0.173
        "height": {"range": "auto", "margin": 0.008, "nominal_prob": 0.3},
        # 跳べという合図: 平均 interval_s 秒に 1 回。window_s の間に跳ぶ。次の合図まで min_gap_s あける
        "jump": {"interval_s": 4.0, "window_s": 0.7, "min_gap_s": 0.8},
    },
    "obs": {"scales": {"height": 10.0}},
    "reward": {
        # 4e-4 だと 5 cm ずれた時に報酬が平らになり, 脚を縮め切った姿勢に座り込んだ (戻る手がかりが無い)
        "height_sigma": 1e-3,
        "scales": {
            "hip_pos": None,           # 車高を変えるので hip を 0 に寄せる罰はやめる
            "base_height": -80.0,      # 目標の車高からのずれの二乗 (balance は -30)
            "tracking_height": 2.0,
            "jump_height": 8.0,
            "jump_air": 4.0,
            "air_no_cmd": -2.0,
            "yaw_rate_sq": -0.1,
        },
    },
}


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        elif v is None:
            base.pop(k, None)
        else:
            base[k] = copy.deepcopy(v)
    return base


TASKS = {"balance": {}, "drive": DRIVE}


def default_cfgs(task="balance"):
    c = copy.deepcopy({"env": ENV, "domain_rand": DOMAIN_RAND, "obs": OBS, "command": COMMAND, "reward": REWARD,
                       "train": TRAIN})
    c["task"] = task
    return _merge(c, TASKS[task])
