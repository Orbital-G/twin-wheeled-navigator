"""STEP をアセンブリ構造ごと読み, 部品名と配置後のバウンディングボックス, 体積を出す"""
import sys
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence, TDF_Label
from OCP.TDataStd import TDataStd_Name
from OCP.TCollection import TCollection_ExtendedString
from OCP.TopLoc import TopLoc_Location
from OCP.IFSelect import IFSelect_RetDone
import cadquery as cq

def load(path):
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    r = STEPCAFControl_Reader(); r.SetNameMode(True); r.SetColorMode(True)
    assert r.ReadFile(path) == IFSelect_RetDone
    r.Transfer(doc)
    return doc

def name_of(lab):
    n = TDataStd_Name()
    if lab.FindAttribute(TDataStd_Name.GetID_s(), n):
        return n.Get().ToExtString()
    return "?"

def walk(st, lab, loc, depth, out):
    if st.IsAssembly_s(lab):
        comps = TDF_LabelSequence(); st.GetComponents_s(lab, comps)
        for i in range(1, comps.Length() + 1):
            c = comps.Value(i)
            ref = TDF_Label(); st.GetReferredShape_s(c, ref)
            walk(st, ref, loc.Multiplied(st.GetLocation_s(c)), depth + 1, out + [name_of(c)])
    else:
        shp = st.GetShape_s(lab).Moved(loc)
        w = cq.Shape.cast(shp)
        sols = w.Solids()
        for s in sols:
            b = s.BoundingBox()
            print("  " * depth + "/".join(out + [name_of(lab)]), f"vol={s.Volume():.1f}",
                  f"bb=({b.xmin:.2f},{b.xmax:.2f}) ({b.ymin:.2f},{b.ymax:.2f}) ({b.zmin:.2f},{b.zmax:.2f})")

if __name__ == "__main__":
    doc = load(sys.argv[1])
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = TDF_LabelSequence(); st.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(st, roots.Value(i), TopLoc_Location(), 0, [])
