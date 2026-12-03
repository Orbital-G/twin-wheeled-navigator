"""電装の STEP を書き出す
- electronics_assembly.step: 胴体座標 (R: x 前, y 左, z 上) の電装一式 (部品ごとに名前と色つき)
- MKS_ESP32_FOC_V1.0_block.step: 基板1枚のブロック, RPi4_block.step, Pi_shelf.step: 基板1枚のブロック (原点は基板の左下角, 基板下面が z=0)
使い方: python3 -I elec_export.py ../out6_nospring/step
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cadquery as cq
import elec, palette
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)

def col(nm):
    for k, v in palette.ELEC.items():
        if nm.startswith(k):
            return cq.Color(*[int(v[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return cq.Color(0.6, 0.6, 0.6)

asm = cq.Assembly(name="TWR_electronics_v0.8")
for nm, s, mat in elec.parts_R():
    asm.add(s, name=nm, color=col(nm))
asm.save(f"{OUT}/electronics_assembly.step")

# 基板1枚 (左下角が原点): 積層の中心 STACK_C, 基板下面 zb の配置から戻す
def local(shapes, W, H, zb):
    a = cq.Assembly()
    for nm, s in shapes:
        a.add(s.translate((-(elec.STACK_C[0] - W / 2), -(elec.STACK_C[1] - H / 2), -zb)), name=nm, color=col(nm))
    return a
mk = [(nm, s) for nm, s, _ in elec.mks_board(0, elec.Z_MKS1, 0)]
local(mk, elec.MKS_W, elec.MKS_H, elec.Z_MKS1).save(f"{OUT}/MKS_ESP32_FOC_V1.0_block.step")
# Pi 4 (左下角が原点, 基板下面が z=0) と棚 (胴体座標のまま。印刷用)
a = cq.Assembly()
for nm, s, _ in elec.pi4():
    a.add(s.translate((-elec.PI_X0, -elec.PI_Y0, -elec.Z_PI)), name=nm, color=col(nm))
a.save(f"{OUT}/RPi4_block.step")
cq.exporters.export(elec.shelf(), f"{OUT}/Pi_shelf.step")
cq.exporters.export(elec.shelf(), f"{OUT}/Pi_shelf.stl", tolerance=0.02, angularTolerance=0.1)
PS = os.path.join(os.path.dirname(os.path.abspath(OUT)), "print_stl")          # 印刷する部品の置き場 (step の隣)
# v0.9: 統合基板の押さえ (4 本とも同じ形。印刷は 4 個)。原点は統合基板側の穴, 棒は +y へ, 下面が z=0
bx, bsg = elec.ib_bracket_xy()[1]
br = [s for n, s, _ in elec.ib_brackets() if n == "IB_bracket_1"][0]
hy = abs(elec.mks_hole_xy()[0][1])
br = br.translate((-bx, -bsg * hy, -(elec.Z_PWR + elec.PCB_T)))
cq.exporters.export(br, f"{OUT}/IB_bracket_x4.step")
if os.path.isdir(PS):
    cq.exporters.export(elec.shelf(), f"{PS}/Pi_shelf.stl", tolerance=0.01, angularTolerance=0.1)
    cq.exporters.export(br, f"{PS}/IB_bracket_x4.stl", tolerance=0.01, angularTolerance=0.1)
print("electronics step ok")
