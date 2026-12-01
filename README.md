# WALTER

**W**heeled **A**uto-balancing **L**eaping **T**wo-legged **E**xperimental **R**obot

足先にタイヤを持つ2脚の倒立振子型ジャンプロボット

左右それぞれ 4節リンクの脚 (hip を 5010 + 5:1 減速で駆動) と車輪 (GM3506) を持つ。設計 (CAD, 電装) と制御の学習 (Genesis + 強化学習) をこのリポジトリで行う。

![全体図](hardware/v0.5.1/views/nospring/sheet_third_angle.png)

## フォルダ

| パス | 中身 |
|---|---|
| [`hardware/v0.5.1/`](hardware/v0.5.1/README.md) | 最新のハードウェア (ばね無し版を採用)。MJCF / URDF / メッシュ / CAD スクリプト |
| [`electronics/`](electronics/) | 統合基板 (KiCad)。MKS ESP32 FOC x2 + Raspberry Pi Zero 2W + IMU |
| [`learning/`](learning/README.md) | 制御の学習 (Genesis + rsl_rl)。学習済みポリシーは `learning/results/`, 録画は [`learning/media/`](learning/media/README.md) |

## 現状

- シミュレーション上で倒立 + 速度・旋回指令への追従を学習済み (`learning/media/balance.mp4`)
- 実機はまだ。ドメインランダム化・外乱・車高指令を追加予定
