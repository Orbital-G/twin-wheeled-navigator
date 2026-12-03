# 電装

| フォルダ | 中身 |
|---|---|
| [`integrated_board/`](integrated_board/README.md) | 統合基板 **v0.7** (KiCad 一式, JLC の BOM と CPL, 生成スクリプト)。Raspberry Pi 4, MKS ESP32 FOC x2, IMU, 電源, 緊急停止をつなぐ |
| [`mks/`](mks/) | MKS ESP32 FOC の改造の図 (股関節側の電流検出抵抗を 2 mΩ に替える, など) |

![システムの全体像](integrated_board/out/system_v0.7.png)

- 部品表はロボット全体で 1 つにまとめてある: [`../hardware/bom/`](../hardware/bom/)
- 最新版だけを置く。過去の版は git の履歴にある
