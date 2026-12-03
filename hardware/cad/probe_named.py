import sys, os, collections, cadquery as cq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step_tree import load, XCAFDoc_DocumentTool, TDF_LabelSequence, TDF_Label, TopLoc_Location, name_of
def collect(path):
    doc = load(path); st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = TDF_LabelSequence(); st.GetFreeShapes(roots); out = []
    def walk(lab, loc, names):
        if st.IsAssembly_s(lab):
            comps = TDF_LabelSequence(); st.GetComponents_s(lab, comps)
            for i in range(1, comps.Length() + 1):
                c = comps.Value(i); ref = TDF_Label(); st.GetReferredShape_s(c, ref)
                walk(ref, loc.Multiplied(st.GetLocation_s(c)), names + [name_of(c)])
        else:
            for s in cq.Shape.cast(st.GetShape_s(lab).Moved(loc)).Solids():
                out.append(("/".join(names), s))
    for i in range(1, roots.Length() + 1): walk(roots.Value(i), TopLoc_Location(), [])
    return out
def cyls(s, cx, cy, axis="z"):
    d = collections.defaultdict(set)
    for f in s.Faces():
        if f.geomType() == "CYLINDER":
            c = f._geomAdaptor().Cylinder(); ax = c.Axis().Direction(); l = c.Axis().Location(); b = f.BoundingBox()
            if axis == "z" and abs(ax.Z()) > 0.99:
                d[(round(c.Radius(), 2), round(l.X() - cx, 2), round(l.Y() - cy, 2))].add((round(b.zmin, 2), round(b.zmax, 2)))
            if axis == "x" and abs(ax.X()) > 0.99:
                d[(round(c.Radius(), 2), round(l.Y() - cx, 2), round(l.Z() - cy, 2))].add((round(b.xmin, 2), round(b.xmax, 2)))
    return d
if __name__ == "__main__":
    path, keys, axis = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    cx, cy = float(sys.argv[4]), float(sys.argv[5])
    for n, s in collect(path):
        if any(k in n for k in keys):
            print("==", n, round(s.Volume(), 1))
            for k, v in sorted(cyls(s, cx, cy, axis).items()):
                if k[0] < 25: print("   r,dx,dy", k, sorted(v))
