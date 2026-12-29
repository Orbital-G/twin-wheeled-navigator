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
    # 胴体の箱 (base の当たり判定, base 座標の中心と半分の寸法) の一番低い角が床からこれ未満なら転倒。None = 見ない
    "body_box": {"pos": [0.011, 0.0, -0.005], "half": [0.101, 0.055, 0.059]},
    "body_clearance": None,   # m
    # リセット時のばらつき
    "init_hip_noise": 0.15,   # rad
    # 立ち姿勢の hip 角。リセットの hip はこのまわりでばらつかせ, 罰 hip_pos はここからのずれ。0 = モデルの立ち姿勢
    "hip_stance": 0.0,        # rad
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
    # 指令の変化の上限 [vx m/s², yaw rad/s²]。None = 指令は段で切り替わる。実機 (Pi) も指令を同じ速さで変える
    "accel": None,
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


# タスク terrain: drive に 傾いて曲がる と 凸凹の地形 を足したもの (動画の 段差・縁石・傾いて曲がる を参考に)。
# ロボットは地形を見ない。段差は車輪で乗り上げられない (数 mm まで) ので, 上がるのは坂かジャンプ。
TERRAIN = {
    "terrain": {
        "horizontal_scale": 0.02,   # m (セルの大きさ)
        "vertical_scale": 0.0005,   # m
        "tile_size": 2.0,           # m (区画)
        "n_tiles": 8,               # 8 x 8 区画 = 16 m 四方
        "weights": [1.0, 3.0, 2.5, 1.5, 1.0],   # flat, curb, platform, bumps, ridge の割合
        "height": [0.01, 0.04],     # m (縁石, 台, 山の高さ。脚で左右の差を吸収できるのは 4 cm ほど)
        "ramp_deg": [6.0, 14.0],    # 坂の傾き (車輪のトルクで上がれるのは 20 度ほどまで)
        "curb_width": [0.12, 0.5],  # m
        "platform_size": [0.6, 1.3],  # m
        "ramp_prob": 0.5,           # 台の辺が坂になっている割合 (残りは切り立った段)
        "bump_height": 0.015,       # m
        "spawn_radius": 0.3,        # m (まわりがこれだけ平らな所に置く)
        "spawn_margin": 1.0,        # m (地形の端から)
        "seed": 0,
    },
    "reward": {
        # 傾いて曲がる: 重力の向きの y の目標 = a / sqrt(a^2 + g^2), a = v * yaw_rate (遠心力の加速度, ここで頭打ち)
        "lean_max_acc": 2.0,        # m/s^2 (約 11.5 度)
        "lean_sigma": 0.003,
        "scales": {
            "tracking_lean": 1.0,
            "hip_sym": None,        # 片輪だけ段に乗る時や傾いて曲がる時は左右の脚の長さが違ってよい
        },
    },
}


# タスク slope: drive に坂の山 (上り → 平ら → 下り) の地形を足したもの。コースのスロープ用。
# drive の重みから始める (train.py --init_from drive)。ロボットは地形を見ないので, Pi の方策の形は drive と同じ
SLOPE = {
    "terrain": {
        "horizontal_scale": 0.02, "vertical_scale": 0.0005, "tile_size": 2.0, "n_tiles": 8,
        "weights": [1.0, 0, 0, 0, 0, 3.0],   # flat, curb, platform, bumps, ridge, hump
        "hump_height": [0.03, 0.08],          # m (仮。コースのスロープの実物が決まったら合わせる)
        "hump_ramp_deg": [6.0, 15.0],
        "hump_top": [0.3, 0.8],               # m (平らな所の長さ)
        "height": [0.01, 0.04], "ramp_deg": [6.0, 14.0], "curb_width": [0.12, 0.5], "platform_size": [0.6, 1.3],
        "ramp_prob": 0.5, "bump_height": 0.015,
        "spawn_radius": 0.3, "spawn_margin": 1.0, "seed": 0,
    },
    "reward": {"scales": {"hip_sym": None}},  # 斜めに上る時は左右の脚の長さが違ってよい
}

# タスク hurdle: 上位の方策 (twr/nav.py)。下位は学習済みの方策を固定して使い, 上位は 10 Hz で [vx, wz, 車高, 跳ぶ] を出す。
# AprilTag を頼りにコースを走る: ハードル 2 本 (しゃがんでくぐる) → 坂の山 (上って下りる) → ジャンプ (床の角材を跳び越す)
HURDLE = {
    "low_level": "slope",          # results/<名前>/policy.pt と cfgs.yaml (坂も走れる下位)
    "decimation": 10,              # 上位の 1 周期 = 下位の 10 周期 (0.1 s, カメラの速さ)
    "episode_length_s": 30.0,
    "push_interval_s": 8.0,        # 下位の押しの外乱 (drive の学習は 4 s)
    "spawn_yaw_deg": 25.0,         # 置いた時の向きのずれ
    "action": {"vx": [-0.2, 0.6], "wz": 1.5},   # m/s, rad/s。車高は下位の範囲全体。跳ぶは 4 つ目が > 0
    # コース (twr/terrain.py の lanes)。寸法は仮。実物が決まったら合わせる
    "course": {
        "n": 32, "width": 1.2, "length": 10.0,  # レーンの数, 幅, 長さ m
        "edge": 0.15,              # m (レーンの端の平らな所。ここを越えたらコースの外)
        "spawn_lateral": 0.1,      # m
        "first": [0.8, 1.5],       # m (置いた所から ハードル 1)
        "gap": [1.0, 2.0],         # m (ハードル 1 → 2)
        "gap_slope": [0.8, 1.5],   # m (ハードル 2 → 坂の上りの始まり)
        "hump_height": [0.03, 0.08], "hump_ramp_deg": [6.0, 15.0], "hump_top": [0.3, 0.8],
        "gap_jump": [0.8, 1.5],    # m (坂の下りの終わり → 角材)
        "jump_height": [0.02, 0.04], "jump_depth": [0.02, 0.06],   # m (床に置いた角材)
        "bar_h": [0.21, 0.30],     # m (ハードルのバーの下の端。立ち姿勢の頭は 0.252, しゃがみ切ると約 0.193)
        "bar_width": [0.36, 0.50], # m (柱の間。ロボットの横幅は車輪の外側で 0.276)
        "bar_radius": 0.01,        # m
        "tag_offset": 0.03,        # m (ハードルの柱の外側)
        "tag_side": 0.35,          # m (坂と角材のタグ: レーンの真ん中から横)
        "tag_z": [0.12, 0.25],     # m (タグの中心の高さ)
        "seed": 0,
    },
    # ハードルの段階づけ: level 0 は立ったままくぐれる高くて広いバー, level 1 で course の bar_h / bar_width。
    # 終わった試行の越えた関門の数 (移動平均) が up を超えたら上げ, down を割ったら下げる
    "curriculum": {"bar_h": [0.28, 0.34], "bar_width": [0.55, 0.60], "up": 1.5, "down": 0.7, "step": 0.01},
    "camera": {
        "pos": [0.109, 0.035, 0.017],   # 胴体の座標 (v0.19: 顔のロボットの左, レンズの台の前面。cad/face19.py の CAM)
        "hfov_deg": 54.0, "vfov_deg": 41.0,  # OV5647 (Raspberry Pi Camera Rev 1.3)
        "range": [0.15, 2.5],      # m (10 cm のタグを 640 x 480 で)
        "max_incidence_deg": 65.0,
        "drop_prob": 0.15,         # 見えているのに検出できない割合 (ブレ)
        "noise_rel": 0.03, "noise_abs": 0.01, "noise_yaw_deg": 3.0,
    },
    "odometry": {"pos": 0.05, "yaw": 0.05, "yaw_per_rad": 0.05},   # 見えない間のずれ (進んだ m, 回った rad あたり)
    "noise": {"vx": 0.05, "wz": 0.1, "height": 0.005},
    "reward": {
        "scales": {
            "progress": 2.0,       # レーンに沿って進む速さ
            "cross": 10.0,         # 関門を 1 つ越えるごと
            "success": 20.0,       # 全部越えた
            "hit": -10.0,          # バーか柱に当たった, コースの外に出た
            "fall": -10.0,
            "crouch": -0.5,        # しゃがんでいる (立ち姿勢との差 x 10)
            "lateral": -0.5,       # レーンの真ん中からの横のずれ
            "jump_cmd": -1.0,      # 跳べの合図を出すたび
            "action_rate": -0.05,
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


# drive に, 振り切り (バンバン) で支えないための罰を足したもの。drive は腰の出力が ±200 で常に上限のトルク
SMOOTH = {"command": {"jump": {"land_after_s": 0.06}},   # 縮める勢いで車輪が一瞬浮いても, 着地で合図を終わらせない
          "reward": {"smooth_free_jump": True,
                     # 滑らかな方策はノイズが小さく, 縮めてから伸ばす跳び方に偶然たどり着かない → 手本の行動を褒める
                     "jump_ref_s": [0.06, 0.1],   # 力ずくで試すと 0.06 s 縮めて 0.1 s 伸ばすと約 33 mm 浮いて転ばない (0.1 s 以上縮めると 9 cm 浮いて転ぶ)
                     "scales": {"action_rate": -0.1, "hip_torque": -0.5, "action_clip": -0.5, "jump_ref": 4.0}}}

# 膝のばねを外した機体 (ばねが壊れた, 付けない時の保険)。腰のモータだけで脚を支える
NOSPRING = {"env": {"knee_spring": False}}

# 低い姿勢 (hip 1.1 rad) で立つ。ばねを外し, hip のトルクが ±0.4 N·m しか出ない実機 (MKS V2.0) 用。モデルは twin_real.xml
# ばねなしで体重を支える hip のトルクは 1.1 rad で約 0.2 N·m (伸ばすほど増え, 0.3 rad では約 0.6 N·m)
# 低い姿勢では前に約 22 deg 傾くと胴体の前の角が床に着く。床をこすって進むのを覚えないよう, 角が床に着いたら転倒にする
LOW = {"command": {"accel": [0.5, 2.0]},   # 段の指令で急に蹴り出さないよう, 指令をなだらかに変える (Pi にも書き出す)
       "env": {"model": "hardware/model/twin_real.xml", "hip_stance": 1.0, "hip_action_offset": 1.0,
               "body_clearance": 0.005},
       # 罰が弱い (action_rate -0.01 だけ) と, 立っている間も hip が小刻みに振れた (2026-12-30)。drive_smooth と同じ考えで
       # 出力の変化と hip のトルクに罰を足す。hip_torque は体重を支える分も罰に入るので drive_smooth (-0.5) より弱く
       # さらに hip_torque の罰があると, 縮め切りの止まり (1.232) に脚を預けて体重を止まりで受け, 加速の時だけ
       # 0.4 rad ほど一気に伸ばして蹴った (2026-12-30)。立ち姿勢からのずれ (hip_pos) と腰の角速度 (hip_vel) を罰する。
       # hip_pos -5: 止まりに預けると 0.23 rad ずれて約 0.5 /s の罰で, 預けて浮くトルクの罰 (約 0.2 /s) より重い
       "reward": {"scales": {"action_rate": -0.1, "hip_torque": -0.2, "action_clip": -0.5,
                             "hip_pos": -5.0, "hip_vel": -0.005}}}

# slope と drive_nospring も振り切らない drive_smooth の罰を重ねる (2026-12-19, v0.19 から)
TASKS = {"balance": [], "drive": [DRIVE], "terrain": [DRIVE, TERRAIN], "slope": [DRIVE, SMOOTH, SLOPE],
         "drive_nospring": [DRIVE, SMOOTH, NOSPRING], "drive_smooth": [DRIVE, SMOOTH],
         "balance_low": [NOSPRING, LOW]}  # 既定に順に重ねる


def default_cfgs(task="balance"):
    if task == "hurdle":
        tr = copy.deepcopy(TRAIN)
        tr["num_steps_per_env"] = 32
        return {"task": task, "nav": copy.deepcopy(HURDLE), "train": tr}
    c = copy.deepcopy({"env": ENV, "domain_rand": DOMAIN_RAND, "obs": OBS, "command": COMMAND, "reward": REWARD,
                       "train": TRAIN})
    c["task"] = task
    c["terrain"] = None
    for over in TASKS[task]:
        _merge(c, over)
    return c
