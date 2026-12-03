# TWIN

**T**win-**W**heeled **I**nverted-pendulum with **N**imble legs

足先にタイヤを持つ2脚の倒立振子型ジャンプロボット

左右それぞれ 4節リンクの脚 (hip を 5010 + 5:1 減速で駆動) と車輪 (GM3506) を持つ。総質量 1.66 kg (ハードウェア v0.10)。設計 (機械, 電装), 制御の学習 (Genesis + 強化学習), 実機で動かすコードをこのリポジトリにまとめる。

![全体図](docs/views/sheet_third_angle.png)

## フォルダ

| パス | 中身 |
|---|---|
| [`hardware/`](hardware/README.md) | 機械 (v0.10)。シミュレーション用モデル `model/twin.xml`, 印刷する部品 `print_stl/`, 部品表 `bom/` |
| [`electronics/`](electronics/README.md) | 電装。統合基板 v0.7 (KiCad) |
| [`docs/`](docs/README.md) | 資料。全体図, 詳細・分解図, MuJoCo の検証ビデオ, 回路図, MKS の改造図 |
| [`learning/`](learning/README.md) | 制御の学習 (Genesis + rsl_rl)。学習済みポリシーは `learning/results/`, 録画は [`learning/media/`](learning/media/README.md) |
| [`raspi/`](raspi/README.md) | Raspberry Pi 4 で動かすコード (これから) |

どのフォルダも最新版だけを置く。過去の版と生成スクリプトは git の履歴にある。

## 現状

- シミュレーション上で倒立 + 速度・旋回指令への追従を学習済み (`learning/media/balance.mp4`)
- 実機はまだ。ドメインランダム化・外乱・車高指令を追加予定
