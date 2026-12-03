"""詳細図: TPU ホイール, 股関節エンコーダのカバー, B 軸まわり (ばね版)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TWR_VARIANT", "spring")
import numpy as np, cadquery as cq, trimesh, tempfile
import matplotlib.pyplot as plt
import shade, layout4 as LY
OUT = sys.argv[1]
def tri(s, tol=0.05):
    f = tempfile.mktemp(suffix=".stl"); cq.exporters.export(s, f, tolerance=tol, angularTolerance=0.2)
    m = trimesh.load(f); os.remove(f); return m
# ホイールの詳細図は wheel_view.py (MuJoCo 描画 + 断面) に移した
# B 軸まわりと股関節エンコーダ (F 座標, +y 側)
up = LY.upper_leg_parts()
col = dict(crank="#d4572a", rod_end="#c8c8c8", rod_M3="#b0b0b0", bolt="#888888", rocker_hub="#e0a020", shaft_B5="#aaaaaa", spring_F7556="#333333",
           spring_arm="#e0a020", spring_stop="#777777", outer_plate="#9aa3ad", post="#9aa3ad", hip_encoder_cap="#5b7d84", AS5048A_hip="#1a6b3c", spacer="#e0a020")
items = []
for nm, s, mat, link in up:
    c = next((v for k, v in col.items() if nm.startswith(k)), "#999999")
    if nm.startswith(("outer_plate", "post")): continue
    items.append((tri(s), c))
fig = plt.figure(figsize=(16, 8))
ax = fig.add_subplot(1, 2, 1, projection="3d")
shade.draw(ax, [it for it in items], ((-25, 75), (20, 95), (-70, 35)), (20, -35)); ax.set_title(f"上脚とB軸まわり ({LY.VARIANT}, 外側プレートは非表示)", fontsize=12)
enc = [(tri(s), col["hip_encoder_cap"] if nm.startswith("hip") else col["AS5048A_hip"]) for nm, s, mat, link in up if nm.startswith(("hip_encoder", "AS5048A_hip"))]
op = [(tri(s), "#9aa3ad") for nm, s, mat, link in up if nm == "outer_plate"]
ax = fig.add_subplot(1, 2, 2, projection="3d")
shade.draw(ax, enc + op, ((25, 75), (70, 95), (-13, 37)), (35, -40)); ax.set_title("股関節エンコーダのカバー (AS5048A, 688ZZ 抜け止め兼用)", fontsize=12)
plt.tight_layout(); plt.savefig(f"{OUT}/detail_B_and_encoder.png", dpi=80); shade.crop(f"{OUT}/detail_B_and_encoder.png")
print("ok")
