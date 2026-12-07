# 録画 (各名前の最新版のみ)

自動生成 (`learning/tools/media.py`)。同じ名前の動画は上書きされる。

| 動画 | 日時 | commit | 条件 | メモ |
|---|---|---|---|---|
| [balance.mp4](balance.mp4) | 2026-12-03 15:15 | 4e4f5c5 | policy_commit=8482efe, iters=599, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0098, 速度誤差 0.0606 m/s, 旋回誤差 0.0769 rad/s |
| [balance_dr.mp4](balance_dr.mp4) | 2026-12-04 01:00 | 7e594ff | policy_commit=7e594ff, iters=2999, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0254, 速度誤差 0.0792 m/s, 旋回誤差 0.1104 rad/s |
| [check_jump.mp4](check_jump.mp4) | 2026-12-07 10:02 | 92e316c+dirty | engine=mujoco, speed=1/4 | 脚の力だけで跳べるか (胴体の傾きは押さえる, 1/4 倍速)。balance のゲインでは車輪が 12.6 mm, drive のゲインでは 76.9 mm / 0.335 s 浮く |
| [drive.mp4](drive.mp4) | 2026-12-05 15:43 | 98ddf97 | policy_commit=46295bd, iters=2999, model=twin | 指令列を流した録画。転倒 1 回。評価: 転倒率 0.1357, 速度誤差 0.1482 m/s, 旋回誤差 0.2811 rad/s, 車高誤差 0.0056 m。録画のジャンプ 3 回: 車輪の浮き 7.7, 6.9, 8.3 cm, 滞空の合計 0.48 s |
| [loop_closure.mp4](loop_closure.mp4) | 2026-12-07 10:02 | 92e316c+dirty | model=twin, dt=0.0005, g=0, hip=0.1sin(1.0Hz) | 無重力で hip を正弦トルク駆動。Genesis 拘束誤差 max 0.06 mm, 受動関節ずれ max 0.034 rad |
| [raspi_sim.mp4](raspi_sim.mp4) | 2026-12-04 01:24 | 342b020 | policy=balance_dr, engine=mujoco | Pi のコードを MuJoCo で動かした (キャリブ, 開始, 指令, 押し, 緊急停止, 再開)。転倒 0 回, 速度誤差 0.05 m/s, 旋回誤差 0.099 rad/s |
| [raspi_sim_drive.mp4](raspi_sim_drive.mp4) | 2026-12-05 15:43 | 98ddf97 | policy=drive, engine=mujoco | Pi のコードを MuJoCo で動かした (DualSense と同じ指示: 走る, ハンドル, しゃがむ, 伸びる, ジャンプ)。転倒 0 回, 車高誤差 0.0048 m, ジャンプ (滞空 / 高さ): 0.23 s / 3.4 cm, 0.27 s / 3.7 cm, 0.30 s / 2.9 cm |
