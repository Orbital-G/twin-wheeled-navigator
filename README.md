# TWIN(**T**win-**W**heeled **I**nverted-pendulum  **N**avigator)

**T**win-**W**heeled **I**nverted-pendulum  **N**avigator

足先にタイヤを持つ2脚の倒立振子型ジャンプロボット

左右それぞれ 4節リンクの脚 (hip を 5010 + 5:1 減速で駆動) と車輪 (GM3506) で構成
総質量：1.96 kg (ハードウェア v0.19, 幅 110, トレッド 206 mm)

![全体図](docs/views/sheet_third_angle.png)

## フォルダ

| パス | 中身 |
|---|---|
| [`hardware/`](hardware/README.md) | メカ(v0.18)：シミュレーション用モデル `model/twin.xml`, 印刷する部品 `print_stl/`, 部品表 `bom/`, 脚の取り付け寸法 [`MOUNTING.md`](hardware/MOUNTING.md) |
| [`electronics/`](electronics/README.md) | 電装（統合基板 v0.8 (KiCad, 配線済み), 顔パネル v0.1 (部品とつなぎ方だけ)） |
| [`docs/`](docs/README.md) | 資料：全体図, 詳細・分解図, MuJoCo の検証ビデオ, 回路図, MKS の改造図 |
| [`learning/`](learning/README.md) | 制御の学習 (Genesis + rsl_rl)。学習済みポリシーは `learning/results/`, 録画は [`learning/media/`](learning/media/README.md) |
| [`raspi/`](raspi/README.md) | Raspberry Pi 4 で動かすコード：方策を 100 Hz で動かす, 状態の管理と安全の確認, MuJoCo でのシミュレーション |
| [`firmware/`](firmware/mks_esp32_foc/README.md) | MKS ESP32 FOC のファームウェア (SimpleFOC)：股関節の PD と車輪のトルク |


## Raspberry Pi の準備

Raspberry Pi 4 に Raspberry Pi OS Lite (64 bit, bookworm) を入れる。ユーザー名は `pi`、ホスト名は `twin` にする (`twin.local` で届く)。Pi に torch や pip のパッケージは入れない (全部 apt)。

**1. パッケージとリポジトリ**

```bash
sudo apt update
sudo apt install -y git i2c-tools python3-numpy python3-yaml python3-serial python3-smbus2 \
    python3-gpiozero python3-lgpio python3-evdev      # 制御, DualSense
sudo apt install -y python3-opencv python3-picamera2  # 自律走行 (カメラと AprilTag)
sudo usermod -aG dialout,i2c,gpio,input,video pi
git clone https://github.com/Orbital-G/twin-wheeled-navigator.git ~/twin-wheeled-navigator
```

**2. `/boot/firmware/config.txt` の最後に足す**

```
dtparam=i2c_arm=on
dtparam=i2c_arm_baudrate=400000
enable_uart=1
dtoverlay=gpio-poweroff,gpiopin=17,active_low=0
```

**3. `/boot/firmware/cmdline.txt`** の行の最後に ` isolcpus=3` を足す (CPU 3 を制御だけに使う)。

**4. 再起動して確かめる**

```bash
i2cdetect -y 1                 # 6a (IMU) と 40 (INA226)
ls /dev/ttyUSB*                # MKS が 2 つ
rpicam-hello --list-cameras    # 顔のカメラ (Rev 1.3, ov5647)
```

**5. DualSense** (使う時): Bluetooth でペアリングする (`bluetoothctl`)。

**6. 自動起動**: 実機で最初に確かめることが済んでから `raspi/systemd/` を入れる。

MKS のファームは Pi ではなく Mac / PC の PlatformIO で書き込む ([`firmware/`](firmware/mks_esp32_foc/README.md))。ペアリング、自動起動、最初に確かめることの順番は [`raspi/README.md`](raspi/README.md)。

## 現状

- シミュレーション上で倒立 + 速度・旋回指令への追従を学習済み。ドメインランダム化と外乱あり (`learning/media/balance_dr.mp4`)
- Raspberry Pi 4 と MKS のコードを作った。Pi のコードを MuJoCo で通しで動かして確認済み (`learning/media/raspi_sim.mp4`)。実機ではまだ動かしていない
- PS5 のコントローラ (DualSense, Bluetooth) で操作できる。前後, 旋回 (ハンドル), 車高 (しゃがむ, 伸びる), ジャンプ。方策 `drive` を使う (`learning/media/drive.mp4`, `learning/media/raspi_sim_drive.mp4`)
- 方策 `balance_dr` は v0.15 (膝のばね TESS-77244) のモデルで学習し直した (転倒率 2.7%, Pi のコードごと MuJoCo で 3 回とも転ばない)。**`drive` と `balance` はまだハードウェア v0.10 のモデルのもの** (学習し直し中)
- 実機のハードウェアはまだ
- ハードウェア v0.12 で脚を作り直した (膝にばね)。MJCF が変わったので, 学習とシミュレーションは作り直しが要る (立ち姿勢のクランク角 -45 → -38.9 度, 膝のばね, 質量)
- ハードウェア v0.14 で膝を φ6 の軸にした。股関節は出力側の AS5048 で整流と位置の制御をする (SimpleFOC の極対数は 7 x 5 = 35 の想定)。[`hardware/MOUNTING.md`](hardware/MOUNTING.md) の 9
- ハードウェア v0.15 で印刷部品の穴のまわりの肉を全部 3 mm 以上 (φ10 以下は 0.75 x 径以上, 軸受の座は 4) にした。膝は 696ZZ と E 形止め輪, 股のセンサの磁石はクランクに圧入した φ4 のピンの先。[`hardware/MOUNTING.md`](hardware/MOUNTING.md) の 12
- 膝のばねを TRUSCO TESS-77244 に変えた (印刷部品は同じ)。紐は立ち姿勢でちょうど張り, 伸ばす側ではたるむ片側だけの力なので, MJCF では関節のばねをやめて `<custom>` の `knee_spring` の値をシミュレーション側で足す形にした (学習とシミュレーションのコードに追加が要る)。[`hardware/README.md`](hardware/README.md) の 膝のばね
- ハードウェア v0.16 で箱を 5 部品に分けた (前 (顔), 後ろ, 側面 x2, 底)。減速機のキャリア上板を φ45.0 に
- ハードウェア v0.17 で膝のばねを脛の外に出した。3506 は脛の内面から M2 x 20 で留める
- ハードウェア v0.18 で箱を片側 25 mm 広げた (トレッド 206 → 256 mm, ケーブルを収めるため)。箱の側面はまだ設計中
