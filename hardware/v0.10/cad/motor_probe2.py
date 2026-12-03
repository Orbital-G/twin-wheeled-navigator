import cadquery as cq, sys, collections
s = cq.importers.importStep(sys.argv[1])
for i, so in enumerate(s.solids().vals()):
    print("=== solid", i)
    d = collections.defaultdict(set)
    for f in so.Faces():
        if f.geomType() == "CYLINDER":
            c = f._geomAdaptor().Cylinder(); ax = c.Axis().Direction(); loc = c.Axis().Location()
            b = f.BoundingBox()
            if abs(ax.Z()) > 0.99:
                d[(round(c.Radius(), 2), round(loc.X(), 1), round(loc.Y(), 1))].add((round(b.zmin, 2), round(b.zmax, 2)))
    for k, v in sorted(d.items()): print("  cyl r,x,y", k, sorted(v))
    pl = collections.Counter()
    for f in so.Faces():
        if f.geomType() == "PLANE":
            n = f.normalAt()
            if abs(n.z) > 0.99:
                b = f.BoundingBox(); pl[(round(f.Center().z, 2), round(max(b.xmax-b.xmin, b.ymax-b.ymin), 1))] += 1
    print("  planes z,size:", sorted(pl.items()))
    other = collections.Counter(f.geomType() for f in so.Faces()); print("  facetypes", dict(other))
