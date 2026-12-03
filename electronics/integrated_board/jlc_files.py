"""JLCPCB 用の部品表 (BOM) と部品位置 (CPL) を作る。THT と手持ちの部品は入れない"""
import csv, os, collections
import pcbnew, sys
from parts import PARTS
sys.path.insert(0, os.path.join(HERE, "..", "jlc")) if False else None
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "jlc"); os.makedirs(OUT, exist_ok=True)
b = pcbnew.LoadBoard(os.path.join(HERE, "twr_ib.kicad_pcb"))
by = {p["ref"]: p for p in PARTS}
rows = collections.OrderedDict(); cpl = []; joints = 0
for fp in sorted(b.GetFootprints(), key=lambda f: f.GetReference()):
    ref = fp.GetReference(); p = by.get(ref)
    if not p or ref.startswith(("H", "TP")) or p.get("asm") in ("手", "手持ち"): continue
    key = p["LCSC"]
    rows.setdefault(key, []).append(ref)
    joints += sum(1 for pd in fp.Pads() if pd.GetAttribute() == pcbnew.PAD_ATTRIB_SMD)
    pos = fp.GetPosition()
    cpl.append([ref, f"{pcbnew.ToMM(pos.x) - 100:.3f}mm", f"{154.76 - pcbnew.ToMM(pos.y):.3f}mm", "Top", f"{fp.GetOrientationDegrees() % 360:.0f}"])
with open(os.path.join(OUT, "twr_ib_bom_jlc.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
    for lcsc, refs in rows.items():
        p0 = by[refs[0]]
        val = p0["val"] if p0["val"].isascii() else (p0.get("desc") or p0["val"])
        if not val.isascii(): val = {"C2986059": "LED green 0603", "C2986058": "LED blue 0603"}.get(lcsc, lcsc)
        if not val.isascii(): val = p0["fp"].split(":")[1]
        w.writerow([val, ",".join(refs), p0["fp"].split(":")[1], lcsc])
with open(os.path.join(OUT, "twr_ib_cpl_jlc.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"]); w.writerows(cpl)
open(os.path.join(OUT, "joints.txt"), "w").write(str(joints))
print("BOM lines", len(rows), "parts", sum(len(v) for v in rows.values()), "SMD joints/board", joints)
