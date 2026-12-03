import itertools, cadquery as cq, actuator as ACT, gears as G
gp = G.make_all(ring_od=ACT.P["shell_od"]); ACT.P["_stub_len"] = 21.0
parts, info = ACT.build(gp)
sh = [(n, s.val() if hasattr(s, "val") else s) for n, s, m in parts]
# 固定子/ロータは複合の可能性があるので fuse
bad = 0
for (n1, a), (n2, b) in itertools.combinations(sh, 2):
    bb1, bb2 = a.BoundingBox(), b.BoundingBox()
    if bb1.xmax < bb2.xmin or bb2.xmax < bb1.xmin or bb1.ymax < bb2.ymin or bb2.ymax < bb1.ymin or bb1.zmax < bb2.zmin or bb2.zmax < bb1.zmin:
        continue
    try:
        v = a.intersect(b).Volume()
    except Exception as e:
        v = -1
    if abs(v) > 0.01:
        bad += 1; print(f"重なり {n1} x {n2}: {v:.2f} mm3")
print("pairs with overlap:", bad)
