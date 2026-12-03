import sys, numpy as np
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from linkage import A, B, solve
import layout as LY
OUT = sys.argv[1]; b = LY.BODY
fig, ax = plt.subplots(figsize=(9, 10))
ax.add_patch(FancyBboxPatch((b["x0"], b["z0"]), b["x1"] - b["x0"], b["z1"] - b["z0"], boxstyle="round,pad=0,rounding_size=10", fc="#eef1f4", ec="k"))
ax.add_patch(Circle(A, 33, fc="#cfd6de", ec="k")); ax.text(*A, "5010+5:1", ha="center", va="center", fontsize=8)
ax.add_patch(Rectangle((-48, -67), 106, 25, fc="#f6d7a7", ec="k")); ax.text(5, -55, "battery 3S", ha="center", fontsize=8)
for zp in [-30, -10]:
    ax.add_patch(Rectangle((-56, zp - 3.4), 68.5, 15.9, fc="#b8e0c8", ec="k", alpha=0.7))
ax.text(-22, -24, "MKS ESP32 FOC x2", ha="center", fontsize=8)
ax.add_patch(Rectangle((-52, 10), 65, 5, fc="#a8d0f0", ec="k")); ax.text(-20, 17, "Pi Zero 2W", ha="center", fontsize=8)
for deg, c, lab in [(-72, "#3b6fb6", "extend limit -72"), (-45, "k", "q=0 (stand) -45"), (12, "#d4572a", "crouch limit +12")]:
    s = solve(np.radians(deg)); C, D, W = s["C"], s["D"], s["W"]
    for P, Q in [(A, C), (C, D), (B, D), (C, W), (D, W)]:
        ax.plot([P[0], Q[0]], [P[1], Q[1]], color=c, lw=2)
    ax.add_patch(Circle(W, 40, fill=False, ec=c, lw=1.5, ls="--"))
    ax.text(W[0] + 43, W[1], f"{lab}\nW z={W[1]:.0f}", color=c, fontsize=8, va="center")
for P, n in [(A, "A"), (B, "B"), (LY.P1, "P1"), (LY.P2, "P2")]:
    ax.plot(*P, "ko", ms=4); ax.text(P[0] + 3, P[1] + 3, n)
ax.axhline(solve(np.radians(-45))["W"][1] - 40, color="g", lw=1); ax.text(-100, solve(np.radians(-45))["W"][1] - 37, "ground (stand)", color="g")
ax.set_aspect("equal"); ax.set_xlim(-110, 200); ax.set_ylim(-260, 70); ax.grid(alpha=0.3)
ax.set_xlabel("x [mm] (front)"); ax.set_ylabel("z [mm]"); ax.set_title("side view (left leg), body frame = design figure origin")
plt.savefig(f"{OUT}/side_view_limits.png", dpi=90, bbox_inches="tight")
