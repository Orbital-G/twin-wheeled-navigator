# docs — 資料 (図とビデオ)

| フォルダ | 中身 |
|---|---|
| [`views/`](views/) | 全体図 (正面, 平面, 側面, 等角, 三面図 `sheet_third_angle.png`), 胴体の中の配置図 (`electronics_*.png`), スイッチの付け方 (`switch_mount.png`), 寸法の数値 (`overall_dims.json`, `electronics_space.json`, `mount_check.json`) |
| [`drawings/`](drawings/) | 詳細図 (断面 `actuator_section.png`, ホイール, 姿勢 `side_three_poses.png`), 分解図 (`exploded/`: 電装の固定, 減速機の番号つき分解図 `actuator_exploded_3d.png`, 減速機の嵌め合い `actuator_fits.png`, 試し片 `actuator_fit_test.png`, 後ろカップの動力線の穴 `actuator_back_cup.png`), 脚 (`leg/`: **取り付け寸法の図** `leg_mounting_v0.15.pdf` と各ページの PNG, 穴の表 `leg_holes_v0.15.csv` と `.json` (斜線と中継基板の範囲も), クランク, 脛, 外側プレートの外形の DXF, 穴のまわりの肉の検査 `holewall_v0.15.json`, `audit2d_v0.15.json`, 3506 の分解図) |
| [`videos/`](videos/) | MuJoCo の検証ビデオ (簡易 PD。学習した方策ではない)。立ち直り, 押し, 屈伸, ジャンプと数値 `results_*.json` |
| [`electronics/integrated_board/`](electronics/integrated_board/) | 統合基板 v0.8 の回路図 (PDF, PNG), 基板の 3D, 配置図, ガーバーの図, JLC の部品の向きの確認図, システムの全体像 |
| [`electronics/mks/`](electronics/mks/) | MKS ESP32 FOC の改造の図 (`mks_rework_v2.png` が最新) |

どれもハードウェア v0.15 (最新版) のもの (ビデオだけ v0.10)。学習の録画は [`../learning/media/`](../learning/media/README.md)。

![全体図](views/sheet_third_angle.png)
