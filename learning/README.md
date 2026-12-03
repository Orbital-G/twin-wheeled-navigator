# learning — 二輪倒立ロボットの学習パッケージ

Genesis (並列シミュレーション) + rsl_rl (PPO)。モデルは `hardware/model/twin.xml` (最新版) を直接読む。

## 構成

| パス | 中身 |
|---|---|
| `twr/robot.py` | MJCF の読み込み。物理パラメータはすべてモデルから読む。構造チェックと Genesis 向けの補正もここ |
| `twr/env.py` | 環境 (倒立 + 速度指令追従)。rsl_rl の VecEnv |
| `twr/cfg.py` | タスク・報酬・学習の設定 (物理パラメータは書かない) |
| `train.py` | 学習 → `results/<exp>/` に最新の結果 + 評価 |
| `play.py` | 学習済みポリシーに決まった指令列を流して録画 → `media/<exp>.mp4` |
| `tools/check_loop_closure.py` | Genesis のループ拘束を MuJoCo と比較 (モデルを変えたら実行) |
| `tools/media.py` | 録画の保存 (名前ごとに最新版 1 本) |
| `tools/export_policy.py` | 方策を Pi 用の `policy.npz` に書き出す (train.py が最後に自動で呼ぶ)。TorchScript と出力が一致するか確かめる |
| `logs/` | 学習中の全チェックポイントと tensorboard。**git に入れない** |
| `results/<exp>/` | 最新の結果だけ。**git に入れる**: `policy.pt` (TorchScript), `policy.npz` (Raspberry Pi 用, numpy だけで動く), `model.pt`, `cfgs.yaml`, `summary.json` |
| `media/` | 録画 (最新版のみ) と一覧 `media/README.md` |

## タスク (倒立 + 速度指令追従)

- 行動 (100 Hz): hip 2 つは位置目標 (PD)、車輪 2 つはトルク。上限は MJCF の `ctrlrange`
- 観測 (実機で取れるもの): IMU の角速度と重力方向, 指令 (vx, yaw rate), hip 角・角速度, 車輪角速度, 前回の行動
- critic だけに渡す特権情報: ベースの並進速度, 高さ, ドメインランダム化の値
- 観測ノイズ、初期姿勢のばらつきあり
- ドメインランダム化 (`cfg.py` の `DOMAIN_RAND`, リセットのたびに env ごとに引き直す): 胴体の質量 (-0.15〜+0.25 kg) と重心 (±1 cm), 車輪と床の摩擦 (0.4〜1.25), 車輪トルクの効き (±25%), hip の PD のゲイン, 行動の遅れ (0〜2 周期), IMU の取り付けの傾き (±2 deg)
- 外乱: 平均 4 秒に 1 回, 胴体の速度を突然変える (水平 ±0.5 m/s, 回転 ±1.5 rad/s)

| exp | 中身 |
|---|---|
| `balance` | ドメインランダム化と外乱なし (最初の版, 比較用) |
| `balance_dr` | ドメインランダム化と外乱あり (今の既定) |

## 実行

```bash
conda activate garage
python learning/train.py --exp balance_dr              # Mac は Metal で 2048 env, CUDA なら 4096 env
python learning/play.py  --exp balance_dr              # 録画
tensorboard --logdir learning/logs
```

## Linux (RTX 5060 Ti) での手順

### 初回の環境構築

```bash
git clone <repo> twin-wheeled-robot && cd twin-wheeled-robot && git checkout Dev
conda create -n garage python=3.12 -y && conda activate garage
# 5060 Ti (Blackwell, sm_120) は CUDA 12.8 以上のビルドが必要
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r learning/requirements.txt
python -c "import torch; print(torch.cuda.get_device_name(), torch.version.cuda)"
python learning/tools/check_loop_closure.py --backend gpu --dt 0.0005 0.002   # 拘束誤差 < 1 mm ならよい
```

録画は画面なしで描画する。うまくいかなければ `export PYOPENGL_PLATFORM=egl` を付ける。

### 学習を回して結果を返す

1. `git pull` (ブランチ `Dev`)
2. 回線が切れても止まらないように `tmux` の中で実行:
   `python -u learning/train.py --exp <exp> [--max_iterations N] 2>&1 | tee train_<exp>.log`
3. 終わったら録画: `python learning/play.py --exp <exp> --backend cpu`
4. `results/<exp>/` と `media/` だけをコミットして push:
   `git add learning/results/<exp> learning/media && git commit -m "Train <exp> on 5060Ti" && git push`
5. `summary.json` の中身 (転倒率・追従誤差・学習時間) を報告

`logs/` は push しない (大きい)。続きから学習するときは `--resume`。
