"""train.py / play.py で共通の処理。"""
from __future__ import annotations

import datetime, json, pathlib, platform, socket, subprocess

import yaml

from .robot import ROOT

LEARNING = ROOT / "learning"
LOGS = LEARNING / "logs"         # 学習中の全チェックポイント・tensorboard (git に入れない)
RESULTS = LEARNING / "results"   # 実験ごとの最新結果 (git に入れる: policy.pt, model.pt, cfgs.yaml, summary.json)


def init_genesis(backend="auto", seed=0, quiet=True):
    import genesis as gs
    b = {"auto": gs.gpu, "gpu": gs.gpu, "cpu": gs.cpu}[backend]  # gs.gpu は CUDA → Metal の順に選ぶ
    gs.init(backend=b, precision="32", seed=seed, logging_level="warning" if quiet else "info", performance_mode=True)
    return gs.device


def default_num_envs(device):
    return {"cuda": 4096, "mps": 2048}.get(device.type, 64)


def git_rev():
    try:
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", "learning/twr", "hardware"])
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "nogit"


def machine():
    import torch
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return f"{socket.gethostname()} ({platform.system()}, {gpu})"


def save_yaml(path, obj):
    pathlib.Path(path).write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True))


def load_yaml(path):
    return yaml.safe_load(pathlib.Path(path).read_text())


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def write_json(path, obj):
    pathlib.Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False))
