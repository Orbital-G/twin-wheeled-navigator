import sys, numpy as np, trimesh, cadquery as cq, tempfile, os
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gears as G, actuator as ACT
import layout4
from matplotlib.patches import Polygon as MP
OUT = sys.argv[1]
gp = G.make_all(ring_od=ACT.P["shell_od"]); parts, info = ACT.build(gp)
col = dict(print="#9aa3ad", motor_stator="#555", motor_rotor="#888", print_rotor="#d4572a", print_out="#3b6fb6",
           steel_out="#222", alu_out="#7fb3d5", magnet_out="#c0392b")
fig, axs = plt.subplots(1, 2, figsize=(15, 8))
for ax, (orig, nrm, ttl) in zip(axs, [((0, 0, 0), (1, 0, 0), "section x=0 (planet at +y)"), ((0, 0, (info["z_gear"][0] + info["z_gear"][1]) / 2), (0, 0, 1), "section at gear plane")]):
    for nm, s, mat in parts:
        f = tempfile.mktemp(suffix=".stl"); cq.exporters.export(s, f, tolerance=0.02, angularTolerance=0.1)
        m = trimesh.load(f); os.remove(f)
        sec = m.section(plane_origin=orig, plane_normal=nrm)
        if sec is None: continue
        p2, T = sec.to_2D() if False else (None, None)
        for ent in sec.discrete:
            pts = ent
            if nrm == (1, 0, 0): xy = pts[:, [1, 2]]
            else: xy = pts[:, [0, 1]]
            ax.add_patch(MP(xy, closed=True, fc=col.get(mat, "#ccc"), ec="k", lw=0.3, alpha=0.85))
    ax.set_aspect("equal"); ax.autoscale(); ax.set_title(ttl); ax.grid(alpha=0.3)
    if nrm == (1, 0, 0):
        ax.set_xlabel("y [mm]"); ax.set_ylabel("z (axis) [mm]")
        for z, t in [(0, "motor mount face"), (info["z_motor_top"], "rotor top"), (info["z_flange_face"], "flange face = side plate"), (info["z_out_flange_top"], "crank seat"), (info["z_stub_tip"], "stub tip / magnet")]:
            ax.axhline(z, color="g", lw=0.5, ls="--"); ax.text(36, z, t, fontsize=8, va="bottom")
plt.tight_layout(); plt.savefig(f"{OUT}/actuator_section.png", dpi=90)
