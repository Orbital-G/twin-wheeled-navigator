"""run.py が残した記録 (~/twin_logs/*.npz) をグラフにする。Mac で実行する (matplotlib が要る)。

  scp pi@twin.local:twin_logs/20261204_101500.npz .
  python raspi/tools/show_log.py 20261204_101500.npz          # 画面に出す
  python raspi/tools/show_log.py 20261204_101500.npz --png    # 同じ名前の .png に保存
"""
import argparse
import json
import pathlib

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    import matplotlib
    if a.png:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(a.log)
    cols = list(z["columns"])
    d = {c: z["data"][:, i] for i, c in enumerate(cols)}
    states = list(z["states"])
    t = d["t"] - d["t"][0]
    fig, ax = plt.subplots(6, 1, figsize=(11, 13), sharex=True)
    ax[0].plot(t, d["state"], drawstyle="steps-post")
    ax[0].set_yticks(range(len(states)), states)
    ax[0].set_title(pathlib.Path(a.log).name)
    ax[1].plot(t, np.degrees(d["tilt"]), label="tilt deg")
    ax[1].plot(t, d["gyro_y"], label="gyro_y rad/s")
    ax[2].plot(t, d["cmd_vx"], label="cmd vx")
    ax[2].plot(t, d["wheel_dq_R"] * 0.04, label="wheel R × r")
    ax[2].plot(t, d["wheel_dq_L"] * 0.04, label="wheel L × r")
    ax[2].plot(t, d["cmd_wz"], "--", label="cmd wz")
    ax[2].plot(t, d["gyro_z"], label="gyro z")
    ax[3].plot(t, d["hip_q_R"], label="hip R")
    ax[3].plot(t, d["hip_q_L"], label="hip L")
    ax[3].plot(t, d["hip_tgt_R"], "--", label="target R")
    ax[3].plot(t, d["hip_tgt_L"], "--", label="target L")
    ax[4].plot(t, d["wheel_tau_R"], label="wheel tau R")
    ax[4].plot(t, d["wheel_tau_L"], label="wheel tau L")
    ax[4].plot(t, d["hip_tau_meas_R"] / 8, label="hip tau R / 8")
    ax[5].plot(t, d["compute_ms"], label="compute ms")
    ax[5].plot(t, d["mks_age_R"] * 1e3, label="MKS R age ms")
    ax[5].plot(t, d["mks_age_L"] * 1e3, label="MKS L age ms")
    ax[5].set_ylim(0, 20)
    ax[-1].set_xlabel("s")
    for x in ax[1:]:
        x.legend(loc="upper right", fontsize=7)
        x.grid(alpha=0.3)
    ev = json.loads(str(z["events"]))
    for e in ev:
        for x in ax:
            x.axvline(e[0] - d["t"][0], color="k", alpha=0.15)
    fig.tight_layout()
    if a.png:
        out = pathlib.Path(a.log).with_suffix(".png")
        fig.savefig(out, dpi=90)
        print(out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
