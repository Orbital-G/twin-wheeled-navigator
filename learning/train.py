"""学習。

  python learning/train.py --exp balance_dr                  # 既定: CUDA があれば 4096 env, Mac (Metal) は 2048 env
  python learning/train.py --exp drive --task drive          # 車高とジャンプの指令あり (DualSense で操作する用)
  python learning/train.py --exp balance --no_dr             # ドメインランダム化と外乱なし (比較用)
  python learning/train.py --exp balance --max_iterations 50 --num_envs 256   # 動作確認
  python learning/train.py --exp slope --task slope --init_from drive  # drive の方策 (actor) から始める

出力:
  learning/logs/<exp>/     全チェックポイントと tensorboard (git に入れない)。同じ exp 名で再実行すると消して作り直す
  learning/results/<exp>/  最新の結果だけ (git に入れる): policy.pt (TorchScript), policy.npz (Pi 用), model.pt, cfgs.yaml, summary.json
"""
import argparse, shutil, sys, time, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from twr.common import LOGS, RESULTS, init_genesis, default_num_envs, git_rev, machine, now, save_yaml, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="balance_dr")
    ap.add_argument("--task", default="balance", choices=["balance", "drive", "terrain", "slope", "hurdle", "drive_nospring", "drive_smooth", "balance_low"],
                    help="balance: 速度と旋回だけ / drive: 車高とジャンプの指令も (DualSense 用)")
    ap.add_argument("--num_envs", type=int, default=None)
    ap.add_argument("--max_iterations", type=int, default=1500)
    ap.add_argument("--backend", default="auto", choices=["auto", "gpu", "cpu"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="logs/<exp>/ の最新チェックポイントから続ける")
    ap.add_argument("--init_from", default=None, help="results/<exp>/model.pt の actor から始める (critic は作り直す)")
    ap.add_argument("--init_std", type=float, default=None, help="--init_from の行動のばらつきをこの値まで広げる (縮み切った探索を戻す)")
    ap.add_argument("--init_level", type=float, default=None, help="hurdle: 段階づけの level をこの値から始める (--init_from hurdle で続ける時)")
    ap.add_argument("--no_eval", action="store_true")
    ap.add_argument("--no_dr", action="store_true", help="ドメインランダム化と外乱なし (exp balance, 比較用)")
    a = ap.parse_args()

    device = init_genesis(a.backend, a.seed)
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from twr.cfg import default_cfgs
    from twr.env import TwrEnv
    from twr.evaluate import evaluate

    n = a.num_envs or default_num_envs(device)
    log_dir = LOGS / a.exp
    ckpts = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])) if a.resume else []
    if not a.resume and log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    cfgs = default_cfgs(a.task)
    if a.no_dr:
        cfgs["domain_rand"]["enabled"] = False
    cfgs["train"]["run_name"] = a.exp
    save_yaml(log_dir / "cfgs.yaml", cfgs)
    print(f"[train] exp={a.exp} envs={n} device={device} commit={git_rev()}")

    if a.task == "hurdle":
        from twr.nav import NavEnv
        env = NavEnv(n, cfgs)
        print("[train] low level:", cfgs["nav"]["low_level"], "head", round(env.top_nom, 3), "half width", round(env.half_w, 3))
        if a.init_level is not None:
            env.level = a.init_level
    else:
        env = TwrEnv(n, cfgs)
        print("[train] model:", env.info.summary())
    runner = OnPolicyRunner(env, cfgs["train"], str(log_dir), device=str(device))
    if ckpts:
        runner.load(str(ckpts[-1]))
        print("[train] resume from", ckpts[-1].name)
    elif a.init_from:
        ck = torch.load(RESULTS / a.init_from / "model.pt", map_location=str(device), weights_only=False)
        if a.init_std:
            sp = ck["actor_state_dict"]["distribution.std_param"]
            sp.clamp_(min=a.init_std)
            print("[train] action std from", a.init_std, sp.tolist())
        runner.alg.load(ck, {"actor": True}, strict=True)
        print("[train] actor from", a.init_from)
    t0 = time.time()
    runner.learn(num_learning_iterations=a.max_iterations, init_at_random_ep_len=True)
    train_min = (time.time() - t0) / 60

    # 結果を results/<exp>/ に (最新版だけ)
    out = RESULTS / a.exp
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    last = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-1]
    shutil.copy(last, out / "model.pt")
    runner.export_policy_to_jit(str(out), "policy.pt")
    save_yaml(out / "cfgs.yaml", cfgs)
    from tools.export_policy import export as export_npz, export_nav
    (export_nav if a.task == "hurdle" else export_npz)(a.exp)  # Raspberry Pi 用 (numpy だけで動く policy.npz)
    summary = {"exp": a.exp, "date": now(), "commit": git_rev(), "machine": machine(), "num_envs": n,
               "iterations": int(last.stem.split("_")[1]), "train_minutes": round(train_min, 1),
               "model": cfgs["env"]["model"] if "env" in cfgs else cfgs["nav"]["low_level"]}
    if a.task == "hurdle":
        from twr.nav import evaluate_nav
        summary.update({"train_" + k.split("/")[-1]: round(float(v), 3) for k, v in env.extras["log"].items()})
        policy = torch.jit.load(str(out / "policy.pt"), map_location=str(device)).eval()
        summary.update(evaluate_nav(env, policy))
    elif not a.no_eval:
        policy = torch.jit.load(str(out / "policy.pt"), map_location=str(device)).eval()
        summary.update(evaluate(env, policy))
    write_json(out / "summary.json", summary)
    print("[train] results ->", out)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
