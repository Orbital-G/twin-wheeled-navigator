# TWIN(**T**win-**W**heeled **I**nverted-pendulum  **N**avigator)

**T**win-**W**heeled **I**nverted-pendulum  **N**avigator

足先にタイヤを持つ2脚の倒立振子型ジャンプロボット

左右それぞれ 4節リンクの脚 (hip を 5010 + 5:1 減速で駆動) と車輪 (GM3506) で構成
総質量：1.66 kg (ハードウェア v0.10)

![全体図](docs/views/sheet_third_angle.png)

## フォルダ

| パス | 中身 |
|---|---|
| [`hardware/`](hardware/README.md) | メカ(v0.10)：シミュレーション用モデル `model/twin.xml`, 印刷する部品 `print_stl/`, 部品表 `bom/` |
| [`electronics/`](electronics/README.md) | 電装（統合基板 v0.8 (KiCad, 配線済み)） |
| [`docs/`](docs/README.md) | 資料：全体図, 詳細・分解図, MuJoCo の検証ビデオ, 回路図, MKS の改造図 |
| [`learning/`](learning/README.md) | 制御の学習 (Genesis + rsl_rl)。学習済みポリシーは `learning/results/`, 録画は [`learning/media/`](learning/media/README.md) |
| [`raspi/`](raspi/README.md) | Raspberry Pi 4 で動かすコード：方策を 100 Hz で動かす, 状態の管理と安全の確認, MuJoCo でのシミュレーション |
| [`firmware/`](firmware/mks_esp32_foc/README.md) | MKS ESP32 FOC のファームウェア (SimpleFOC)：股関節の PD と車輪のトルク |


## 現状

- シミュレーション上で倒立 + 速度・旋回指令への追従を学習済み。ドメインランダム化と外乱あり (`learning/media/balance_dr.mp4`)
- Raspberry Pi 4 と MKS のコードを作った。Pi のコードを MuJoCo で通しで動かして確認済み (`learning/media/raspi_sim.mp4`)。実機ではまだ動かしていない
- PS5 のコントローラ (DualSense, Bluetooth) で操作できる。前後, 旋回 (ハンドル), 車高 (しゃがむ, 伸びる), ジャンプ。方策 `drive` を使う (`learning/media/drive.mp4`, `learning/media/raspi_sim_drive.mp4`)。ジャンプは車輪が 4〜7 cm 浮く程度
- 実機のハードウェアはまだ
