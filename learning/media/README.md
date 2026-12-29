# 録画 (各名前の最新版のみ)

自動生成 (`learning/tools/media.py`)。同じ名前の動画は上書きされる。

| 動画 | 日時 | commit | 条件 | メモ |
|---|---|---|---|---|
| [balance.mp4](balance.mp4) | 2026-12-03 15:15 | 4e4f5c5 | policy_commit=8482efe, iters=599, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0098, 速度誤差 0.0606 m/s, 旋回誤差 0.0769 rad/s |
| [balance_dr.mp4](balance_dr.mp4) | 2026-12-04 01:00 | 7e594ff | policy_commit=7e594ff, iters=2999, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0254, 速度誤差 0.0792 m/s, 旋回誤差 0.1104 rad/s |
| [balance_low.mp4](balance_low.mp4) | 2026-12-29 09:45 | 716c78f | policy_commit=716c78f, iters=2998, model=twin_real | 指令列を流した録画。転倒 1 回。評価: 転倒率 0.2141, 速度誤差 0.1412 m/s, 旋回誤差 0.0844 rad/s |
| [check_jump.mp4](check_jump.mp4) | 2026-12-07 10:02 | 92e316c+dirty | engine=mujoco, speed=1/4 | 脚の力だけで跳べるか (胴体の傾きは押さえる, 1/4 倍速)。balance のゲインでは車輪が 12.6 mm, drive のゲインでは 76.9 mm / 0.335 s 浮く |
| [drive.mp4](drive.mp4) | 2026-12-14 09:45 | b976635 | policy_commit=b301b35, iters=3998, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.1099, 速度誤差 0.1462 m/s, 旋回誤差 0.2107 rad/s, 車高誤差 0.0057 m。録画のジャンプ 3 回: 車輪の浮き 5.8, 5.7, 8.3 cm, 滞空の合計 0.45 s |
| [drive_nospring.mp4](drive_nospring.mp4) | 2026-12-20 08:28 | a02c724 | policy_commit=bd0c264, iters=1499, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0493, 速度誤差 0.1016 m/s, 旋回誤差 0.0887 rad/s, 車高誤差 0.0041 m。録画のジャンプ 3 回: 車輪の浮き 0.1, 2.4, 3.8 cm, 滞空の合計 0.20 s |
| [drive_smooth.mp4](drive_smooth.mp4) | 2026-12-20 08:27 | a02c724 | policy_commit=7cb6d1c, iters=1999, model=twin | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0615, 速度誤差 0.0994 m/s, 旋回誤差 0.0953 rad/s, 車高誤差 0.0054 m。録画のジャンプ 3 回: 車輪の浮き 3.0, 2.6, 4.3 cm, 滞空の合計 0.36 s |
| [hurdle.mp4](hurdle.mp4) | 2026-12-20 12:36 | 9403ce6+dirty | policy_commit=33d4bb3+dirty, iters=699, low=slope, seed=5 | 上位の方策で本来のコース (ハードル 2 つ → 坂 → 角材のジャンプ) を 1 本。ハードル・タグは画面に描き込んだもの。result: success  gates 4/4。評価 (1024 本): 全部越えた 0.828, 当たり 0.021, 転倒 0.11 |
| [loop_closure.mp4](loop_closure.mp4) | 2026-12-19 18:33 | 310a1db | model=twin, dt=0.0005, g=0, hip=0.1sin(1.0Hz) | 無重力で hip を正弦トルク駆動。Genesis 拘束誤差 max 0.06 mm, 受動関節ずれ max 0.034 rad |
| [raspi_sim.mp4](raspi_sim.mp4) | 2026-12-04 01:24 | 342b020 | policy=balance_dr, engine=mujoco | Pi のコードを MuJoCo で動かした (キャリブ, 開始, 指令, 押し, 緊急停止, 再開)。転倒 0 回, 速度誤差 0.05 m/s, 旋回誤差 0.099 rad/s |
| [raspi_sim_drive.mp4](raspi_sim_drive.mp4) | 2026-12-14 09:45 | b976635 | policy=drive, engine=mujoco | Pi のコードを MuJoCo で動かした (DualSense と同じ指示: 走る, ハンドル, しゃがむ, 伸びる, ジャンプ)。転倒 0 回, 車高誤差 0.003 m, ジャンプ (滞空 / 高さ): 0.25 s / 2.7 cm, 0.23 s / 2.7 cm, 0.25 s / 3.0 cm |
| [raspi_sim_drive_nospring.mp4](raspi_sim_drive_nospring.mp4) | 2026-12-20 08:28 | a02c724 | policy=drive_nospring, engine=mujoco, knee_spring=False | Pi のコードを MuJoCo で動かした (DualSense と同じ指示: 走る, ハンドル, しゃがむ, 伸びる, ジャンプ)。転倒 0 回, 車高誤差 0.0039 m, ジャンプ (滞空 / 高さ): 0.13 s / 3.5 cm, 0.14 s / 3.5 cm, 0.14 s / 3.7 cm |
| [raspi_sim_drive_smooth.mp4](raspi_sim_drive_smooth.mp4) | 2026-12-20 08:27 | a02c724 | policy=drive_smooth, engine=mujoco, knee_spring=True | Pi のコードを MuJoCo で動かした (DualSense と同じ指示: 走る, ハンドル, しゃがむ, 伸びる, ジャンプ)。転倒 0 回, 車高誤差 0.0059 m, ジャンプ (滞空 / 高さ): 0.13 s / 3.7 cm, 0.13 s / 3.7 cm, 0.14 s / 3.7 cm |
| [raspi_sim_hurdle.mp4](raspi_sim_hurdle.mp4) | 2026-12-21 20:45 | 30ce877 | policy=hurdle + slope, engine=mujoco, camera=rendered | Pi のコードを MuJoCo で動かした自律走行。顔のカメラの画像 (MuJoCo で描いた AprilTag) を Pi と同じ検出に通し, 上位の方策 → 下位の方策。越えた関門 4/4 (Pi の数え 4), ハードルに当たった 0 回, 転倒 0 回, 関門の推定の誤差 0.065 m |
