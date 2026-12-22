# raspi — Raspberry Pi 4 で動かすコード

学習した方策を 100 Hz で動かし、TWIN を倒立させる。MKS ESP32 FOC (2 枚) のファームウェアは [`../firmware/mks_esp32_foc/`](../firmware/mks_esp32_foc/README.md)。

```
 IMU (I2C) ──┐                         ┌── MKS-R (USB) ── 股関節 R (PD 1 kHz), 車輪 R (トルク)
             ├─ Pi 4: 姿勢の推定 → 観測 → 方策 (numpy) ─┤
 ボタン, 緊急停止 (GPIO) ─┘    ↑ 指令 (UDP: PC の teleop.py / Bluetooth: DualSense)  └── MKS-L (USB) ── 股関節 L, 車輪 L
```

- 方策の出力は、股関節の**目標角**と車輪の**トルク**。股関節の PD は MKS の中で 1 kHz で回す。ゲインは policy.npz から読む (学習と同じ。balance は kp 8 / kd 0.3, drive は跳ぶために kp 20 / kd 0.1)。
- 方策は 2 種類。`config.yaml` の `policy.exp` で選ぶ。
  - `balance_dr`: 前後と旋回だけ
  - `drive`: 前後と旋回に加えて、車高 (しゃがむ, 伸びる) とジャンプ。DualSense で操作する時はこちら
- Pi に torch は入れない。方策は `learning/results/<exp>/policy.npz` を numpy で計算する。M3 で 1 回 0.015 ms なので、Pi 4 でも 0.2 ms ほどの見込み (周期は 10 ms)。
- 関節の向きと原点は、学習のモデルと同じものに MKS のファームがそろえる。そろえるための値は Pi が持っていて、起動のたびに MKS へ送る。
  - モータの向き (`config.yaml`)
  - 減速比
  - 股関節の原点 (キャリブの値)

## 構成

| パス | 中身 |
|---|---|
| `run.py` | 本体。`--sim` で Mac のシミュレーション (MuJoCo) |
| `config.yaml` | 機体ごとの設定。**「仮」の値は実機で確かめてから直す** |
| `twinpi/controller.py` | 100 Hz のループ、状態の管理、安全のための確認、記録 |
| `twinpi/robot.py` | MKS x2、IMU、電池、GPIO をまとめる (実機とシミュレーションで共通) |
| `twinpi/mks.py`, `protocol.py` | MKS との通信 (USB シリアル 921600 bps、CRC 付きのフレーム) |
| `twinpi/sensors.py` | IMU (LSM6DSO32, 0x6A) と電池 (INA226, 0x40) |
| `twinpi/attitude.py` | 姿勢の推定 (Mahony)。方策に渡す「重力の向き」を出す |
| `twinpi/obs.py`, `policy.py` | 観測ベクトル (学習と同じ並びとスケール) と方策 |
| `twinpi/gpio_io.py`, `commands.py` | ボタン、緊急停止、LED、PC からの指示 (UDP) |
| `twinpi/sim.py`, `scenario.py` | Mac 用。MuJoCo の世界と、MKS のファームの真似 (FakeMks)、人の操作の台本 |
| `power.py` | 電源ボタンで Pi を正しく落とす |
| `tools/check_imu.py` | IMU の向きを確かめる |
| `tools/flash_mks.sh` | MKS にファームを書く (Releases から落とす) |
| `tools/check_mks.py` | MKS の左右を決める、モータとエンコーダの向きを確かめる |
| `tools/teleop.py` | PC のキーボードで動かす |
| `tools/show_log.py` | 走らせた記録をグラフにする (Mac) |
| `systemd/` | 起動したら自動で動かす設定 |
| `tests/` | テスト (`python -m pytest raspi/tests`) |

## 状態とボタン

| 状態 | 青 LED | 中身 | 次へ |
|---|---|---|---|
| INIT | 速い点滅 | 起動直後。2 秒動かさずにジャイロのずれを測る。MKS の返事を待つ | 自動 |
| NEED_CALIB | 2 回ずつ点滅 | 股関節の原点がまだ無い | 脚を縮めてキャリブのボタンを**長押し 3 秒** |
| IDLE | ゆっくり点滅 | モータは切れている | 手で立てて持ち、キャリブのボタンを**短く押す** (か PC から start) |
| RUNNING | 点灯 | 方策で倒立している | 短く押す / PC から stop → IDLE |
| ESTOP | 速い点滅 | 緊急停止 (MKS の電源が無い) | 解除すると IDLE (**自分では動き出さない**) |
| FAULT | 速い点滅 | MKS か IMU の異常 | 直ると IDLE |

**RUNNING から抜ける条件** (どれでもモータを切る):
- 緊急停止
- 転倒 (傾きが 0.8 rad = 46°。学習の終了条件と同じ)
- MKS の状態が 40 ms 来ない、または MKS からエラーが来た
- IMU が読めない
- 股関節が可動域から 0.15 rad 外れた (キャリブの誤り)
- 電池が少ない (1 セル 3.3 V)
- 停止の指示

**開始の条件**:
- 緊急停止が押されていない
- MKS が 2 枚とも準備できている
- キャリブ済み
- 傾きが 0.35 rad (20°) 以内
- 股関節が可動域の中にある

**キャリブ**: 股関節の AS5048 は v0.14 から減速機の出力側 (クランクに圧入したピンの先の磁石) にあるので, センサの 1 回転 = 関節の 1 回転 (`config.yaml` の `mks.hip.sensor_gear: 1`)。原点 (関節 0 rad の時のセンサの値) だけを測る。
- **やり方**: 脚をいっぱいに縮めて (車輪を胴体に近づけて) 止まりに押し当てたまま、ボタンを長押しする。その位置を方策の可動域の上の端 (モデルの値, v0.15 は +1.309 rad) として原点を決める。膝のばねが縮める向きに逆らうので, しっかり押し当てる。
- 値は `~/.config/twin/calib.yaml` に残るので、電源を切っても測り直さなくてよい。
- 電源を入れ直した後も角度は一つに決まる (可動域 1.70 rad < 2π)。
- センサの磁石かクランクを外したら測り直す。
- v0.10 まではセンサがモータ軸にあった (`sensor_gear: 5`)。その時は可動域が 2π/5 = 1.26 rad より狭い必要があり, v0.15 の可動域では角度が決まらない。

## Mac でのシミュレーション

```bash
conda activate garage
python raspi/run.py --sim             # 人の操作の台本 (twinpi/scenario.py) を流す
python raspi/run.py --sim --record    # learning/media/raspi_sim.mp4 に録画
python raspi/run.py --sim --exp drive --record   # 車高とジャンプ (DualSense と同じ指示) → raspi_sim_drive.mp4
python -m pytest raspi/tests          # テスト (約 40 秒)
```

**PS5 のコントローラで動かす** (発表会のデモ用)。MuJoCo を実時間で回して窓に映す。Pi と同じ割り当て (下の「DualSense で動かす」) に加えて, ○ で起こす (転んだ時), □ で押す, 右スティックで見る向き, R3 (右スティックの押し込み) で後ろから追いかけるカメラとふつうのカメラを切り替え, R2 で引いて広く映す, PS で終わる。画面の右上に顔のカメラ (`--nav` では見つけたタグに丸), 左上 (状態の下) に各モータの電流の見込み (関節トルク / (減速比 x トルク定数)。白線は最近の最大, 赤線は MKS の目安 6 A) を出す。コントローラが無い時はキーボード (矢印, Space でジャンプ, Enter で開始 / 停止, R で起こす, F で全画面) で動かせる。

```bash
pip install pygame                          # 一度だけ (conda env garage)
python raspi/run.py --sim --pad             # 方策は drive_smooth。起動の 6 秒はキャリブ, そのあと OPTIONS で開始
python raspi/run.py --sim --pad --nav       # コースを置き, △ で自律走行
python raspi/run.py --sim --pad --fullscreen
python raspi/run.py --sim --pad --no-look    # 右スティックを使わない (壊れて勝手に値が出るコントローラ用。見る向きは動かない)
```

DualSense は Mac のシステム設定 → Bluetooth でつなぐ (PS ボタンと Create ボタンをライトが速く点滅するまで長押し)。USB の線でもよい。

**シミュレーションの中身**: Pi のコード (`controller`, `robot`, `mks`, `protocol`) は実機と同じものを使う。外側だけを差し替える。
- **MuJoCo の世界**: 学習の Genesis とは別の物理エンジン。
- **FakeMks**: MKS のファームと同じ計算をし、通信も同じバイト列でやり取りする。
- **人の操作の台本**: 台本の流れは次のとおり。
  1. 手で持つ → 脚を縮めてキャリブ → ボタンで開始
  2. 指令: 前進 → 停止 → 旋回 → 後退 → 弧を描く
  3. 前と横から押す
  4. 緊急停止 → 起こして持つ → 解除 (動かないこと) → PC から開始 → 停止

**結果** (乱数の種 5 通り、2026-12-04):

| 方策 | 転倒 | 走行中の最大傾き | 速度誤差 | 旋回誤差 |
|---|---|---|---|---|
| `balance_dr` (ばらつき + 押しで学習) | **0 / 5** | 13〜16° | 0.05 m/s | 0.10 rad/s |
| `balance` (ばらつきなし) | 5 / 5 (前から押されて転ぶ) | 60° | — | — |

**drive の結果** (乱数の種 10 通り、2026-12-05)。台本: 走る → ハンドル → しゃがむ (0.14 m) → 伸びる (0.19 m) → その場でジャンプ → 走りながらジャンプ → 押す → ジャンプ:

| 転倒 | 車高の誤差 | ジャンプ (15 回) |
|---|---|---|
| **0 / 10** | 0.5 cm | 30 回とも両輪が浮く。滞空 0.14〜0.34 s、胴体が 2.6〜4.2 cm 上がる |

前の版は 5 回中 1 回、押された後の着地で転んだ。学習では着地でジャンプの合図を観測から消していたが、Pi は 0.7 s 出し続けるので食い違っていた。合図を Pi と同じ形にして学習し直したら転ばなくなった。

ジャンプで脚を縮め切った時、股関節が一瞬だけ可動域を 0.16 rad 越える (MuJoCo の止まりは柔らかい)。このため可動域の外の確認は、0.1 s 続いた時だけ止める (`control.hip_out_s`)。

キャリブで求めた股関節の角度と本当の角度の差は 0.02〜0.03 rad。MuJoCo の可動域の端が少し柔らかいためで、実機の止まりならもっと小さい。

**テストで確かめていること**:
- 通信の形式が Python とファームで同じ
- キャリブの計算 (可動域のどの角度でも関節角が一つに決まる)
- 姿勢の推定
- 方策の numpy 版と TorchScript 版の一致
- 観測が学習の環境と同じ
- シミュレーションで通しで動く
- 次の場合に開始しない: 傾いている時、キャリブ前
- 車輪の向きを間違えると転ぶが、すぐにモータを切る
- Pi が止まると、MKS が 50 ms でモータを切る

## Pi の準備

OS とパッケージの入れ方は [トップの README](../README.md#raspberry-pi-の準備)。

自動で起動する設定は、最初に確かめることが全部済んでから入れる:

```bash
sudo cp ~/twin-wheeled-navigator/raspi/systemd/*.service /etc/systemd/system/
sudo systemctl enable --now twin-power.service   # 電源ボタン (これは先に入れてよい)
sudo systemctl enable --now twin.service         # 制御
journalctl -u twin -f                            # 様子を見る
```

## 最初に確かめること (この順で)

**1. MKS のファーム**: `raspi/tools/flash_mks.sh` で書き込む (トップの README の「Raspberry Pi の準備」)。そのあと左右を決める:

```bash
python3 raspi/tools/check_mks.py                              # 見つかったポートと side
python3 raspi/tools/check_mks.py --port /dev/ttyUSB0 --set-side R
python3 raspi/tools/check_mks.py --port /dev/ttyUSB1 --set-side L
```

**2. IMU の向き**: `python3 raspi/tools/check_imu.py` を実行し、表示の説明どおりに倒してみる。合わなければ `config.yaml` の `imu.R_body_imu` を直す。

**3. エンコーダの向き**: 車輪を浮かせて `python3 raspi/tools/check_mks.py --watch` を実行する。合わなければ `config.yaml` の `mks.hip.sign`、`mks.wheel.sign` を直す。
- 脚を縮めると、股関節の `dq` が +
- 車輪を前へ回すと、車輪の `dq` が +

**4. 車輪のトルクの向き**: 車輪を浮かせたまま `--wheel-test 0.03` を実行する。両輪が前へ回ればよい。
- 3 が合っているのに逆へ回る場合は、モータの線 (相) の順番かファームの設定の問題。ファームの README を見る。

**5. キャリブ**: `python3 raspi/run.py` を動かす。
1. ロボットを手に持ち、脚をいっぱいに縮めたまま、キャリブのボタンを 3 秒押す。
2. そのあと `check_mks.py --watch` で、脚を伸ばし切った時に股関節の `q` が約 −0.47、縮め切った時に約 +0.70 になるかを見る。

**6. 股関節の PD**: `check_mks.py --hip-hold` を実行し、手で脚を押してばねのように戻るかを見る。
- 戻らずに逃げていく場合は、トルクの向きが逆。

**7. 最初の倒立**:
- 車輪の下にマットを敷く。
- 胴体を紐で上から吊るすか、すぐ受けられるように手を添える。
- 手で立てて持ち、ボタンを短く押して開始する。
- 速度指令は 0 のまま、まず立つかだけを見る。
- うまくいかなければ記録 (`~/twin_logs/`) を Mac に持ってきて `show_log.py` で見る。

## 動かす

PC で次を実行する。`teleop.py` は curses を使うので、Mac と Linux の端末で動く。

```bash
python3 raspi/tools/teleop.py twin.local
```

| キー | 動き |
|---|---|
| ↑↓ | 前後 (0.1 m/s ずつ) |
| ←→ | 旋回 (0.3 rad/s ずつ) |
| space | 0 にする |
| Enter | 開始 |
| x | 停止 |
| c | キャリブ |

- 速度指令は学習した範囲 (±0.6 m/s、±2 rad/s) に切る。急には変えない (1 m/s²、4 rad/s²)。
- 指令が 0.5 秒来なければ 0 にする (止まって立つ)。

## DualSense (PS5 のコントローラ) で動かす

`config.yaml` で `policy.exp: drive`、`commands.dualsense: true` にする。DualSense と PC の teleop は同時に使わない (後から来た指令で上書きされる)。

| 操作 | 動き |
|---|---|
| 左スティック 上下 | 前後 |
| 左スティック 左右 | 旋回 (ハンドル)。斜めに倒すと弧を描く。**移動は左スティックだけ** (右スティックは使わない) |
| R1 を押したまま | 速く (最高 0.6 m/s, 2 rad/s。離していると半分) |
| L2 (アナログ) | しゃがむ。深く引くほど低い (最低は方策の車高の範囲の下の端) |
| 十字 ↑ / ↓ | 普段の車高を 1 cm ずつ上げる / 下げる (方策の車高の範囲の中) |
| L1 | 普段の車高を立ち姿勢の高さに戻す |
| × | ジャンプ (連打しても 1.5 s に 1 回) |
| OPTIONS | 開始と停止。止まっている時に押すと開始 (手で立てて持ってから)、走っている時に押すと停止 (モータを切るので手で受ける) |

- ライトバーの色で状態が分かる: 青 IDLE、緑 RUNNING、赤 ESTOP / FAULT、橙 キャリブ前。
- 電源を切る、遠くへ行くなどで切れたら、0.5 秒で前後と旋回が 0 になる。車高は普段の高さに戻る。止まって立つ。
- 割り当て (×, ○ など) と速さは `config.yaml` の `dualsense` で変える。
- `balance_dr` の方策でも前後と旋回は使える。車高とジャンプは無視する。

**ペアリング** (一度だけ): DualSense の PS ボタンと Create ボタン (左上の小さいボタン) を、ライトが速く点滅するまで同時に長押しする。そのまま Pi で:

```bash
bluetoothctl
  scan on              # "DualSense Wireless Controller" と出たらアドレスを控える
  pair XX:XX:XX:XX:XX:XX
  trust XX:XX:XX:XX:XX:XX   # 次からは PS ボタンを押すだけでつながる
  connect XX:XX:XX:XX:XX:XX
  quit
```

確かめ方: `python3 -m evdev.evtest` で "DualSense Wireless Controller" を選び、スティックとボタンの値が出るか見る。

ライトバーの色を変えるには、書き込みの権限が要る (無くても操作はできる)。`/etc/udev/rules.d/99-dualsense.rules`:

```
SUBSYSTEM=="leds", KERNEL=="input*:rgb:indicator", RUN+="/bin/chmod 666 /sys%p/multi_intensity /sys%p/brightness"
```

**ジャンプについて**: 跳ぶ力は脚の hip (5010 + 5:1、1.2 N·m) だけ。MuJoCo で胴体の傾きを押さえて試すと、車輪が約 37 mm、0.2 s 浮く (`learning/tools/check_jump.py`)。段差を越えるほどではなく、小さく跳ねる程度。着地で hip と 4 節リンクに衝撃がかかるので、実機で初めて試す時は柔らかい床で、低い車高から。

## 自律走行 (AprilTag)

上位の方策 (`learning/results/hurdle`) が, 顔のカメラで見た AprilTag (tag36h11) とオドメトリから次の関門の位置を推定し, 下位の方策 (slope) に速さ・旋回・車高・ジャンプを指示する。

```bash
sudo apt install -y python3-opencv python3-picamera2
python3 raspi/run.py --nav          # 走り出してから DualSense の △ (か {"cmd": "nav"}) で始める / やめる
python raspi/run.py --sim --nav     # Mac: MuJoCo にコースとタグを置き, 描いたカメラの画像で通しで走る
```

- コース (関門の順, タグの番号と位置, 高さ) は `config.yaml` の `nav.course`。今の値は仮。
- カメラの内部の値 (`nav.camera.K`, `dist`) はチェッカーボードで測って書く (書かなければ画角から)。

## 記録

`run.py` を止めるたびに `~/twin_logs/<日時>.npz` を残す。中身は 1 周期ごとの次の値:
- 傾き、ジャイロ、加速度
- 股関節の角度、関節の速度
- 指令、方策の出力、股関節の目標、車輪のトルク
- MKS の状態の古さ、電池、計算時間

Mac にコピーして、次のように見る:

```bash
scp pi@twin.local:twin_logs/<日時>.npz .
python raspi/tools/show_log.py <日時>.npz
```

## 安全

- **緊急停止はハードウェアで切れる**。MKS 2 枚の電源を切る回路で、Pi のソフトからは解除できない。ソフトは状態を読んで ESTOP にするだけ。
- **MKS のウォッチドッグ**: Pi からの指令が 50 ms 来なければ、MKS が自分でモータを切る (Pi が固まった時のため)。
- **ソフトの確認**: 転倒、MKS の異常、可動域の外れでモータを切る。止まってから倒れるので、手で受けられるようにしておく。
- **起動しても動き出さない**: 動き出すのは、ボタンを押した時か PC から start を送った時だけ。

## 仮の値 (実機で確かめる)

| 値 | 場所 | 確かめ方 |
|---|---|---|
| IMU の向き `R_body_imu` | `config.yaml` | `check_imu.py` |
| モータとエンコーダの向き `sign` | `config.yaml` | `check_mks.py --watch`, `--wheel-test` |
| トルク定数 `kt` (5010: 0.0265, GM3506: 0.09 N·m/A) | `config.yaml` | モータの KV か、ばねばかりで測る。方策はトルクで学習しているので、ずれると効きが変わる (学習では車輪のトルクの効きを ±25% ばらつかせてある) |
| 電池のセル数 (4S) | `config.yaml` | 使う電池 |
| キャリブの姿勢 (縮め切り = +0.698 rad) | `config.yaml` | CAD の可動域と実機の止まりが同じか |
| MKS のピン、極対数、電流のゲイン | `firmware/mks_esp32_foc/src/main.cpp` | ファームの README |
