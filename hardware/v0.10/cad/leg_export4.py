"""右脚 (支給の下脚 + 整理した 3506 + 上脚) を支給ユニットの座標で STEP にし, 図を描く"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cadquery as cq, trimesh, tempfile
import matplotlib.pyplot as plt
import shade, layout4 as LY, motor3506 as M3
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
inv = LY.unit_trsf(LY.W0, LY.C0, LY.D0).Inverted()
low = LY.lower_leg_parts(); up = LY.upper_leg_parts()
keep = [p for p in low] + [p for p in up if p[0] in ("crank", "rod_end_D", "rod_end_B", "rod_M3", "bolt_D_M3", "rocker_hub_B")]
COL = dict(unit_bottom="#44636a", unit_encoder="#5b7d84", unit_C="#333333", unit_phi6="#999999", unit_Insert="#c8a040",
           m3506_stator="#8c9197", m3506_rotor="#26262b", m3506_AS5048A="#1a6b3c", m3506_shaft="#bbbbbb", m3506_magnet="#c03030",
           wheel_tpu="#2a2a2e", crank="#d4572a", rod_end="#c8c8c8", rod_M3="#b0b0b0", bolt="#888888", rocker_hub="#e0a020")
def col(n):
    return next(v for k, v in COL.items() if n.startswith(k))
asm = cq.Assembly(name=f"leg_RIGHT_v0_4_{LY.VARIANT}")
U = []
for nm, s, mat, link in keep:
    su = LY.moved(s, inv)
    U.append((nm, su))
    c = shade.hex2rgb(col(nm))
    asm.add(su, name=nm, color=cq.Color(*c, 1))
asm.save(f"{OUT}/leg_RIGHT_assembly_unit_frame.step")
# 上脚だけ (支給ユニット座標)
for nm, su in U:
    if nm in ("crank", "rocker_hub_B", "wheel_tpu"):
        cq.exporters.export(su, f"{OUT}/upper_{nm}_RIGHT_unit_frame.step")
# 図: 組立と, x_u 方向に分解
def tri(s):
    f = tempfile.mktemp(suffix=".stl"); cq.exporters.export(s, f, tolerance=0.05, angularTolerance=0.25)
    m = trimesh.load(f); os.remove(f); return m
EXP = [("unit_bottom", 0), ("unit_C", 0), ("unit_Insert", 0), ("unit_phi6", -10), ("crank", -16), ("rod_end", -16), ("rod_M3", -16),
       ("rocker_hub", -16), ("bolt", -26), ("unit_encoder", -28), ("m3506_AS5048A", -40), ("m3506_magnet", -55), ("m3506_shaft", -55),
       ("m3506_stator", -70), ("m3506_rotor", -90), ("wheel_tpu", -115)]
items0, items1 = [], []
for nm, su in U:
    m = tri(su); c = col(nm)
    items0.append((m, c))
    dx = next(v for k, v in EXP if nm.startswith(k))
    m2 = m.copy(); m2.apply_translation([dx, 0, 0]); items1.append((m2, c))
fig = plt.figure(figsize=(17, 9))
ax = fig.add_subplot(1, 2, 1, projection="3d"); shade.draw(ax, items0, ((-60, 40), (-50, 50), (-45, 160)), (18, -130)); ax.set_title("右脚 組立 (外側から)", fontsize=14)
ax = fig.add_subplot(1, 2, 2, projection="3d"); shade.draw(ax, items1, ((-160, 30), (-50, 50), (-45, 160)), (14, -120)); ax.set_title("右脚 分解 (左ほど外側)", fontsize=14)
plt.tight_layout(); plt.savefig(f"{OUT}/leg_RIGHT.png", dpi=80); shade.crop(f"{OUT}/leg_RIGHT.png")
# 3506 だけの分解図 (モータ座標)
m = M3.build()
order = [("encoder_cover", 0), ("AS5048A_board", 10), ("magnet_6x3", 22), ("shaft_35", 30), ("stator", 40), ("rotor", 62)]
items = []
for k, dz in order:
    mm = tri(cq.Workplane().add(m[k])); mm.apply_translation([0, 0, dz]); items.append((mm, "#%02x%02x%02x" % tuple(int(255 * v) for v in M3.COLORS[k])))
fig = plt.figure(figsize=(8, 10)); ax = fig.add_subplot(projection="3d")
shade.draw(ax, items, ((-30, 30), (-30, 30), (-5, 95)), (20, -55))
for k, dz in order:
    zc = (m[k].BoundingBox().zmin + m[k].BoundingBox().zmax) / 2 + dz
    ax.text(26, 26, zc, "  " + k, fontsize=11)
ax.set_title("GM3506 整理後の 6 ボディ (z 方向に分解)", fontsize=13)
plt.savefig(f"{OUT}/GM3506_clean_exploded.png", dpi=85); shade.crop(f"{OUT}/GM3506_clean_exploded.png")
print("ok")
