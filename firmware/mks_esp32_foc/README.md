# MKS ESP32 FOC のファームウェア

片脚に 1 枚。2 つのモータを SimpleFOC で電流 (トルク) を指令して動かす。Pi (`raspi/`) とは USB シリアルでやり取りする。

| モータ | 端子 | つなぐもの | エンコーダ | 電流の検出 |
|---|---|---|---|---|
| 0 | J4 | 股関節 5010 + 5:1 | AS5048A (SPI, CLK 18 / MISO 19 を車輪と共有, CSn 5) | R20, R26 を 2 mΩ に替えた → IO39, IO36 |
| 1 | J5 | 車輪 GM3506 | AS5048A (SPI, CLK 18 / MISO 19 を股関節と共有, CSn 23) | 10 mΩ のまま → IO35, IO34 |

## エンコーダの線 (AS5048A, SPI)

MKS ESP32 FOC V1.0 のエンコーダ端子 J1, J2 は 6 ピン (5V, 3.3V, SDA, SCL, I, GND)。MOSI はセンサの側で 3.3V につなぐ。

**既定 (`ENC_SHARED_BUS=1`, FW v4 から, 実機の配線)**: 2 個で CLK と MISO を共有し, CS だけ分ける。

| 端子のピン | 股関節の AS5048A | 車輪の AS5048A |
|---|---|---|
| J1 の 3.3V | VDD3V3 と VDD5V と **MOSI** | VDD3V3 と VDD5V と **MOSI** |
| J1 の SCL (SCL_0, IO18) | CLK | CLK |
| J1 の SDA (SDA_0, IO19) | MISO | MISO |
| J1 の GND | GND | GND |
| J2 の SCL (SCL_1, IO5) | CSn | — |
| J2 の SDA (SDA_1, IO23) | — | CSn |
| 5V, I, J2 の 3.3V / GND | つながない | つながない |

- IO5 は起動時の状態を決めるピン (ストラッピング) だが, CSn は入力なので起動に影響しない。
- 起動時は両方の CS を High にしてから SPI を始める (片方の CS が浮いていると 2 個の MISO がぶつかる)。

**1 個に 1 つの端子 (`-DENC_SHARED_BUS=0`, FW v3 の配線)**:

| 端子のピン | AS5048A |
|---|---|
| 3.3V | VDD3V3 と VDD5V (3.3 V で動かす。MISO の電圧が ESP32 に合う) と **MOSI** |
| SCL | CLK (J1: IO18, J2: IO5) |
| SDA | MISO (J1: IO19, J2: IO23) |
| I | CSn (J1: IO15, J2: IO13) |
| GND | GND |
| 5V | つながない |

- MOSI が常に High なので, 送るコマンドは毎回「角度を読む」(0xFFFF) になる。エラーフラグは消せないので見ず, パリティで読み違いを捨てる (`src/as5048a.h`)。
- 20 回 (約 2 ms) 続けて読めなければセンサの故障 (`F_SENSOR_ERR`) としてモータを切る。
- SPI は 1 MHz。

- **Pi → MKS**:
  - CONFIG: 起動のたびに送る。モータの向き、減速比 (トルクの換算)、センサの回転 / 関節の回転 (`sensor_gear`, 角度の換算)、トルク定数、上限、股関節の原点
  - COMMAND: 100 Hz。股関節の目標角と kp, kd、車輪のトルク
- **MKS → Pi**: STATE を 250 Hz で送る。関節の角度、角速度、エンコーダの生の値、電流、トルク、フラグ
- **股関節**: MKS の中で PD を 1 kHz で回す。車輪はトルクをそのまま出す。
- **ウォッチドッグ**: COMMAND が 50 ms 来なければモータを切る。
- **通信の形式**: `src/protocol.h`。Pi 側の `raspi/twinpi/protocol.py` と**同時に直す**。`raspi/tests/test_units.py` が、両方の形が同じかを確かめる。

## 書き込み

ふだんは **Pi から書く**。ビルドしたものを GitHub Releases の `fw-v<版>` に置いてあり, スクリプトが落として, つないである MKS 全部に書く (esptool)。股関節の電気角の原点と左右の設定は消えない。

```bash
sudo apt install -y esptool          # 一度だけ
cd ~/twin-wheeled-navigator && git pull
raspi/tools/flash_mks.sh             # 版はリポジトリの src/protocol.h の FW_VERSION に合わせる
```

MKS が書き込みに入らない時は, BOOT ボタンを押したまま RST を押して離す。

**ファームを直した時** (Mac): `src/protocol.h` の `FW_VERSION` を上げてコミットし, `./release.sh` でビルドして Releases に置く。ビルドは PlatformIO (`~/.platformio`)。手元で直接書くなら `pio run -t upload --upload-port /dev/cu.usbserial-*`。

版は次のとおりにそろえてある (2026-12-20 にビルドを確認、RAM 7.5%、Flash 23.5%):
- espressif32 6.0.1 (Arduino-ESP32 2.0.6)
- SimpleFOC 2.3.3

SimpleFOC 2.3.4 からは Arduino-ESP32 3.x が必要なので、2.3.3 に固定している。

## 最初の起動

- 最初の起動の時、SimpleFOC がモータの電気角の原点を測るために、モータを少し回す (股関節と車輪がそれぞれ数度動く)。
  - **脚と車輪を浮かせて**電源を入れる。
  - 測った値は ESP32 の不揮発メモリに残り、次からはモータを動かさずに起動する。立った姿勢のまま電源を入れても大丈夫。
- モータかエンコーダを付け替えたら、測り直す。
  - コマンド: `python3 raspi/tools/check_mks.py --port ... --clear-align`
  - 消すと再起動し、次の起動でまた回して測る。
- 左右 (`R` / `L`) を `check_mks.py --set-side` で書く。これも不揮発メモリに残る。

## 仮の値 (`src/main.cpp` の上の方)

| 値 | 今の値 | 確かめ方 |
|---|---|---|
| ピン | PWM と電流は MKS の例のプログラム (MKS-ESP32FOC V1.0) と同じ | ボードの版の回路図 |
| エンコーダ | AS5048A (SPI)。ピンは V1.0 の回路図から | 最初に `check_mks.py --watch` で角度が回した分だけ動くか (止めた時に跳ばないか) を見る |
| 極対数 | 股関節 7 x 5 = 35 (`M0_POLE_PAIRS`)、GM3506: 11 | 股関節の AS5048 は減速機の出力側 (v0.14 から) なので, SimpleFOC にはセンサ 1 回転あたりの電気角の周回 (5010 の 7 x 減速比 5) を渡す。違うと最初の起動で SimpleFOC が警告を出す。減速機のガタは電気角では 35 倍に効くので, 整流が乱れないか実物で確かめる |
| 電源電圧 | 16 V (4S) | 電池 |
| 電流のゲイン | INA181 の 50 倍 | ボードの部品 |
| 電流ループの PI | 股関節 P 0.5 / I 50、車輪 P 3 / I 300 | 下の「電流ループの調整」 |
| 相抵抗 | 5010: 0.15 Ω、GM3506: 5.6 Ω | テスタ (電圧で動かす時だけ使う) |
| 原点合わせの電圧 | 股関節 0.6 V (相に 2〜4 A)、車輪 2 V (`M0_ALIGN_V`, `M1_ALIGN_V`) | 最初の起動で `check_mks.py` に `DRIVER_ERR` が出たら, 減速機の渋さに負けて回り切れていない。股関節を 0.8〜1.0 V に上げる (2 V だと MKS の 1 相 6 A を越える) |

## 電流ループの調整

最初は、電流を測らずに電圧でトルクを出すほうが動かしやすい。
- `platformio.ini` の `-DTORQUE_BY_VOLTAGE=1` を有効にする。
- この場合は電流 = 電圧 / 相抵抗 で出す。相抵抗が合っていればトルクもおおむね合う。

電流で動かす時 (既定):
1. `check_mks.py --wheel-test` で、電流 (iq) が指令に追いつくかを見る。
2. 振動するなら P を下げる。遅れるなら I を上げる。
- 股関節はシャントを 2 mΩ にしたので、電圧の分解能が粗い。I を主にして効かせる。

## トルクの向きについて

ファームは、関節のトルクをモータの電流に次の式で直す:

```
電流 = sensor_direction × sign × 関節のトルク / (減速比 × トルク定数)
```

- `sensor_direction` は SimpleFOC が最初の起動で測る。モータの線の順番が変わっても、エンコーダの向きとそろう。
- そのため、Pi の `config.yaml` の `sign` (エンコーダの向き → 関節の向き) さえ合っていれば、トルクの向きも合う。
