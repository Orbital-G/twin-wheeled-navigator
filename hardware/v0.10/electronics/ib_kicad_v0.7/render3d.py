"""STEP (KiCad の出力) を色つきで読み, MuJoCo で 3D の絵にする"""
import sys, os, numpy as np
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv
from OCP.TDF import TDF_LabelSequence, TDF_Label
from OCP.Quantity import Quantity_Color
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.TopAbs import TopAbs_REVERSED


def load(path):
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    r = STEPCAFControl_Reader(); r.SetColorMode(True); r.SetNameMode(True)
    assert r.ReadFile(path) == 1
    r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    groups = {}

    def color_of(lab=None, shape=None):
        c = Quantity_Color()
        for kind in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
            if lab is not None and ct.GetColor_s(lab, kind, c): return (c.Red(), c.Green(), c.Blue())
            if shape is not None and ct.GetColor(shape, kind, c): return (c.Red(), c.Green(), c.Blue())
        return None

    def add_shape(shape, col, fcol, orig):
        BRepMesh_IncrementalMesh(shape, 0.05, False, 0.3, True)
        ex = TopExp_Explorer(shape, TopAbs_FACE); ex0 = TopExp_Explorer(orig, TopAbs_FACE)
        while ex.More():
            f = TopoDS.Face_s(ex.Current())
            fc = fcol.get(hash(ex0.Current())) or col or (0.6, 0.6, 0.6)
            ex0.Next()
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(f, loc)
            if tri is not None:
                tr = loc.Transformation()
                n = tri.NbNodes()
                P = np.array([[tri.Node(i).Transformed(tr).X(), tri.Node(i).Transformed(tr).Y(), tri.Node(i).Transformed(tr).Z()] for i in range(1, n + 1)])
                T = np.array([[tri.Triangle(i).Value(1), tri.Triangle(i).Value(2), tri.Triangle(i).Value(3)] for i in range(1, tri.NbTriangles() + 1)]) - 1
                if f.Orientation() == TopAbs_REVERSED: T = T[:, ::-1]
                key = tuple(round(x, 2) for x in fc)
                g = groups.setdefault(key, [[], [], 0])
                g[0].append(P); g[1].append(T + g[2]); g[2] += len(P)
            ex.Next()

    def walk(lab, loc, inherited):
        col = color_of(lab=lab) or inherited
        if st.IsAssembly_s(lab):
            comps = TDF_LabelSequence(); st.GetComponents_s(lab, comps)
            for i in range(1, comps.Length() + 1):
                c = comps.Value(i)
                ref = TDF_Label(); st.GetReferredShape_s(c, ref)
                cl = st.GetLocation_s(c)
                walk(ref, loc.Multiplied(cl), color_of(lab=c) or col)
        else:
            shp = st.GetShape_s(lab)
            fcol = {}
            subs = TDF_LabelSequence(); st.GetSubShapes_s(lab, subs)
            for i in range(1, subs.Length() + 1):
                sl = subs.Value(i); sc = color_of(lab=sl)
                if sc is None: continue
                ex = TopExp_Explorer(st.GetShape_s(sl), TopAbs_FACE)
                while ex.More():
                    fcol[hash(ex.Current())] = sc; ex.Next()
            add_shape(shp.Moved(loc), col, fcol, shp)
    free = TDF_LabelSequence(); st.GetFreeShapes(free)
    for i in range(1, free.Length() + 1):
        walk(free.Value(i), TopLoc_Location(), None)
    out = {}
    for k, (Ps, Ts, _) in groups.items():
        out[k] = (np.vstack(Ps), np.vstack(Ts))
    return out


if __name__ == "__main__":
    import pickle
    g = load(sys.argv[1])
    print({k: len(v[1]) for k, v in g.items()})
    pickle.dump(g, open(sys.argv[2], "wb"))
