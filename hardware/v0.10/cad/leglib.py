"""ユーザー支給の下脚ユニット (BottomLegUnit_RIGHT) を読み, 4節リンクの寸法と外形を返す"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cadquery as cq
from shapely.geometry import Polygon, MultiPolygon
from probe_named import collect

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref", "BottomLegUnit_RIGHT.step")
# 支給モデル座標 (u): x = 板厚方向, (y, z) = 脚の平面。W=(0,0), C=(0,140), D=(28.5, 90.6366)
W_U = np.array([0.0, 0.0]); C_U = np.array([0.0, 140.0]); D_U = np.array([28.5, 90.636551984287])

def load_unit():
    return collect(REF)

def outline(parts=None, x_cut=5.0):
    parts = parts or load_unit()
    leg = [s for n, s in parts if n.startswith("bottom_leg")][0]
    import trimesh, tempfile
    f = tempfile.mktemp(suffix=".stl"); cq.exporters.export(cq.Workplane().add(leg), f, tolerance=0.05, angularTolerance=0.2)
    m = trimesh.load(f); os.remove(f)
    sec = m.section(plane_origin=(x_cut, 0, 0), plane_normal=(1, 0, 0))
    polys = [Polygon(p[:, [1, 2]]) for p in sec.discrete]
    polys.sort(key=lambda p: -p.area)
    outer = polys[0]
    for h in polys[1:]:
        if outer.contains(h.representative_point()): outer = outer.difference(h)
    return outer, leg

def frame_from(W, C, D):
    """支給座標 (y,z) -> 胴体座標 (x,z) の写像 (W, C, D の胴体座標から作る)"""
    u = (C - W) / np.linalg.norm(C - W)
    n = (D - W - np.dot(D - W, u) * u); n /= np.linalg.norm(n)
    def f(p):
        p = np.atleast_2d(p)
        return W + np.outer(p[:, 1], u) + np.outer(p[:, 0], n)
    return f, u, n
