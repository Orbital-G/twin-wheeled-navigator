# 録画 (各名前の最新版のみ)

自動生成 (`learning/tools/media.py`)。同じ名前の動画は上書きされる。

| 動画 | 日時 | commit | 条件 | メモ |
|---|---|---|---|---|
| [balance.mp4](balance.mp4) | 2026-12-03 15:15 | 4e4f5c5 | policy_commit=8482efe, iters=599, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0098, 速度誤差 0.0606 m/s, 旋回誤差 0.0769 rad/s |
| [balance_dr.mp4](balance_dr.mp4) | 2026-12-04 01:00 | 7e594ff | policy_commit=7e594ff, iters=2999, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0254, 速度誤差 0.0792 m/s, 旋回誤差 0.1104 rad/s |
| [check_jump.mp4](check_jump.mp4) | 2026-12-07 10:02 | 92e316c+dirty | engine=mujoco, speed=1/4 | 脚の力だけで跳べるか (胴体の傾きは押さえる, 1/4 倍速)。balance のゲインでは車輪が 12.6 mm, drive のゲインでは 76.9 mm / 0.335 s 浮く |
| [drive.mp4](drive.mp4) | 2026-12-14 09:45 | b976635 | policy_commit=b301b35, iters=3998, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.1099, 速度誤差 0.1462 m/s, 旋回誤差 0.2107 rad/s, 車高誤差 0.0057 m。録画のジャンプ 3 回: 車輪の浮き 5.8, 5.7, 8.3 cm, 滞空の合計 0.45 s |
| [drive_nospring.mp4](drive_nospring.mp4) | 2026-12-16 04:25 | a65de42 | policy_commit=9a88d82, iters=1999, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.1465, 速度誤差 0.1403 m/s, 旋回誤差 0.206 rad/s, 車高誤差 0.0052 m。録画のジャンプ 3 回: 車輪の浮き 6.2, 6.4, 7.5 cm, 滞空の合計 0.46 s |
| [drive_smooth.mp4](drive_smooth.mp4) | 2026-12-16 13:28 | 3cf3782 | policy_commit=8db0df7, iters=3398, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0449, 速度誤差 0.102 m/s, 旋回誤差 0.088 rad/s, 車高誤差 0.0047 m。録画のジャンプ 3 回: 車輪の浮き 2.3, 2.0, 3.9 cm, 滞空の合計 0.33 s |
| [hurdle.mp4](hurdle.mp4) | 2026-12-16 03:12 | 8ccb602 | policy_commit=cb10332, iters=799, low=slope, seed=5 | 上位の方策で本来のコース (ハードル 2 つ → 坂 → 角材のジャンプ) を 1 本。ハードル・タグは画面に描き込んだもの。result: success  gates 4/4。評価 (256 本): 全部越えた 0.785, 当たり 0.055, 転倒 0.121 |
| [loop_closure.mp4](loop_closure.mp4) | 2026-12-07 10:02 | 92e316c+dirty | model=twin, dt=0.0005, g=0, hip=0.1sin(1.0Hz) | 無重力で hip を正弦トルク駆動。Genesis 拘束誤差 max 0.06 mm, 受動関節ずれ max 0.034 rad |
| [raspi_sim.mp4](raspi_sim.mp4) | 2026-12-04 01:24 | 342b020 | policy=balance_dr, engine=mujoco | Pi のコードを MuJoCo で動かした (キャリブ, 開始, 指令, 押し, 緊急停止, 再開)。転倒 0 回, 速度誤差 0.05 m/s, 旋回誤差 0.099 rad/s |
| [raspi_sim_drive.mp4](raspi_sim_drive.mp4) | 2026-12-14 09:45 | b976635 | policy=drive, engine=mujoco | Pi のコードを MuJoCo で動かした (DualSense と同じ指示: 走る, ハンドル, しゃがむ, 伸びる, ジャンプ)。転倒 0 回, 車高誤差 0.003 m, ジャンプ (滞空 / 高さ): 0.25 s / 2.7 cm, 0.23 s / 2.7 cm, 0.25 s / 3.0 cm |
| [raspi_sim_drive_nospring.mp4](raspi_sim_drive_nospring.mp4) | 2026-12-16 04:25 | a65de42 | policy=drive_nospring, engine=mujoco, knee_spring=False | Pi のコードを MuJoCo で動かした (DualSense と同じ指示: 走る, ハンドル, しゃがむ, 伸びる, ジャンプ)。転倒 0 回, 車高誤差 0.0032 m, ジャンプ (滞空 / 高さ): 0.25 s / 3.0 cm, 0.30 s / 3.1 cm, 0.27 s / 3.1 cm |
| [raspi_sim_drive_smooth.mp4](raspi_sim_drive_smooth.mp4) | 2026-12-16 13:43 | 3cf3782 | policy=drive_smooth, engine=mujoco, knee_spring=True | Pi のコードを MuJoCo で動かした (DualSense と同じ指示: 走る, ハンドル, しゃがむ, 伸びる, ジャンプ)。転倒 0 回, 車高誤差 0.0057 m, ジャンプ (滞空 / 高さ): 0.13 s / 3.6 cm, 0.14 s / 3.7 cm, 0.14 s / 3.7 cm |
