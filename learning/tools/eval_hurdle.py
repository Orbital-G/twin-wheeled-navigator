"""学習済みの上位の方策 (results/<exp>/policy.pt) を本来のコースで評価して summary.json に書く。

  python learning/tools/eval_hurdle.py --exp hurdle --num_envs 256
"""
from __future__ import annotations

import argparse, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twr.common import RESULTS, init_genesis, load_yaml, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="hurdle")
    ap.add_argument("--num_envs", type=int, default=256)
    ap.add_argument("--backend", default="auto", choices=["auto", "gpu", "cpu"])
    a = ap.parse_args()
    device = init_genesis(a.backend, 1)
    import torch
    from twr.nav import NavEnv, evaluate_nav
    out = RESULTS / a.exp
    cfgs = load_yaml(out / "cfgs.yaml")
    env = NavEnv(a.num_envs, cfgs)
    policy = torch.jit.load(str(out / "policy.pt"), map_location=str(device)).eval()
    res = evaluate_nav(env, policy)
    p = out / "summary.json"
    summary = json.loads(p.read_text()) if p.exists() else {"exp": a.exp}
    summary.update(res)
    write_json(p, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
