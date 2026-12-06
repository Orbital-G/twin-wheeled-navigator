# 電装

| フォルダ | 中身 |
|---|---|
| [`integrated_board/`](integrated_board/README.md) | 統合基板 **v0.8** (KiCad 一式, 配線済み, ガーバー, JLC の BOM と CPL)。Raspberry Pi 4, MKS ESP32 FOC x2, IMU, 電源, 緊急停止をつなぐ |
| [`face_panel/`](face_panel/README.md) | 顔パネル **v0.1** (部品とつなぎ方だけ。基板は顔のデザインが決まってから)。目の RGB LED, 測距センサ, I2C のマイコン (seesaw) |

![システムの全体像](../docs/electronics/integrated_board/system_v0.7.png)

- 回路図の PDF・基板の絵・MKS の改造図は [`../docs/electronics/`](../docs/electronics/)
- 部品表はロボット全体で 1 つにまとめてある: [`../hardware/bom/`](../hardware/bom/)
- 最新版だけを置く。過去の版は git の履歴にある
