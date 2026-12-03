# docs — 資料 (図とビデオ)

| フォルダ | 中身 |
|---|---|
| [`views/`](views/) | 全体図 (正面, 平面, 側面, 等角, 三面図 `sheet_third_angle.png`), 胴体の中の配置図 (`electronics_*.png`), スイッチの付け方 (`switch_mount.png`), 寸法の数値 (`overall_dims.json`, `electronics_space.json`, `mount_check.json`) |
| [`drawings/`](drawings/) | 詳細図 (断面 `actuator_section.png`, エンコーダ, ホイール, 姿勢), 分解図 (`exploded/`: 右脚, 電装の固定, 減速機), 脚ユニット (`leg/`) |
| [`videos/`](videos/) | MuJoCo の検証ビデオ (簡易 PD。学習した方策ではない)。立ち直り, 押し, 屈伸, ジャンプと数値 `results_*.json` |
| [`electronics/integrated_board/`](electronics/integrated_board/) | 統合基板 v0.8 の回路図 (PDF, PNG), 基板の 3D, 配置図, ガーバーの図, JLC の部品の向きの確認図, システムの全体像 |
| [`electronics/mks/`](electronics/mks/) | MKS ESP32 FOC の改造の図 (`mks_rework_v2.png` が最新) |

どれもハードウェア v0.10 (最新版) のもの。学習の録画は [`../learning/media/`](../learning/media/README.md)。

![全体図](views/sheet_third_angle.png)
