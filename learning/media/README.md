# 録画 (各名前の最新版のみ)

自動生成 (`learning/tools/media.py`)。同じ名前の動画は上書きされる。

| 動画 | 日時 | commit | 条件 | メモ |
|---|---|---|---|---|
| [balance.mp4](balance.mp4) | 2026-12-01 17:03 | d022433 | policy_commit=d022433, iters=599, model=nospring | 指令列を流した録画。転倒 0 回。評価: 転倒率 0.0356, 速度誤差 0.0731 m/s, 旋回誤差 0.0869 rad/s |
| [loop_closure.mp4](loop_closure.mp4) | 2026-12-01 16:26 | bbab903 | model=nospring, dt=0.0005, g=0, hip=0.1sin(1.0Hz) | 無重力で hip を正弦トルク駆動。Genesis 拘束誤差 max 0.07 mm, 受動関節ずれ max 0.028 rad |
