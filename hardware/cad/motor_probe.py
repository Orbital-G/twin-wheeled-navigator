import cadquery as cq, sys, collections
s = cq.importers.importStep(sys.argv[1])
bb = s.val().BoundingBox(); print("BB", [round(v,2) for v in (bb.xmin,bb.xmax,bb.ymin,bb.ymax,bb.zmin,bb.zmax)])
sol = s.solids().vals(); print("solids", len(sol))
for i, so in enumerate(sol):
    b = so.BoundingBox(); print(i, [round(v,2) for v in (b.xmin,b.xmax,b.ymin,b.ymax,b.zmin,b.zmax)], round(so.Volume(),1))
