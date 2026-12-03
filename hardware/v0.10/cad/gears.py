"""
5:1 遊星歯車の歯形生成 (創成シミュレーション)
 sun 12T / planet 18T x3 / ring 48T, 圧力角25度, 転位なし
 外歯: ラックカッタ創成, 内歯: 遊星と同歯数のピニオンカッタ創成
 bl: 各ギアの歯厚減少量 [mm] (FDM用バックラッシ)
"""
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely import affinity

DEF = dict(m=1.0, alpha_deg=25.0, Zs=12, Zp=18, Zr=48, N=3, c=0.25, rack_tip_r=0.25, bl=0.10)


def _rack_tooth(m, al, c, bl, tip_r):
    w0 = (np.pi * m / 2 + bl) / 2
    vt = -(1 + c) * m
    vb = 3 * m
    wt = w0 + vt * np.tan(al)
    wb = w0 + vb * np.tan(al)
    poly = Polygon([(-wt, vt), (wt, vt), (wb, vb), (-wb, vb)])
    rt = tip_r * m
    return poly.buffer(-rt, resolution=16).buffer(rt, resolution=16)


def external_gear(Z, P, bl=None, extra_tip=0.0, steps=300):
    m = P["m"]; al = np.radians(P["alpha_deg"]); c = P["c"]
    bl = P["bl"] if bl is None else bl
    r = m * Z / 2
    ra = r + m + extra_tip
    blank = Point(0, 0).buffer(ra, resolution=256)
    tooth = _rack_tooth(m, al, c, bl, P["rack_tip_r"])
    span = 3.5 * m
    gaps = []
    for s in np.linspace(-span, span, steps):
        phi = s / r
        t = affinity.translate(tooth, -s, r)
        gaps.append(affinity.rotate(t, -phi, origin=(0, 0), use_radians=True))
    gap = unary_union(gaps)
    allg = unary_union([affinity.rotate(gap, 360.0 * k / Z, origin=(0, 0)) for k in range(Z)])
    g = blank.difference(allg).simplify(0.003)
    return g, dict(r=r, ra=ra, rf=r - m * (1 + c))


def internal_gear(P, od, steps=600):
    m = P["m"]; c = P["c"]; Zr = P["Zr"]; Zc = P["Zp"]
    cutter, ci = external_gear(Zc, P, bl=-P["bl"], extra_tip=c * m, steps=200)
    cutter = affinity.rotate(cutter, 180.0 / Zc, origin=(0, 0))
    rr = m * Zr / 2; rc = m * Zc / 2; ac = rr - rc
    r_in = ac + ci["rf"] + c * m
    blank = Point(0, 0).buffer(od / 2, resolution=256).difference(Point(0, 0).buffer(r_in, resolution=256))
    th_span = np.radians(360.0 / Zr) * 2.2
    cuts = []
    for th in np.linspace(-th_span, th_span, steps):
        psi = -th * rr / rc
        cc = affinity.rotate(cutter, np.degrees(psi), origin=(0, 0))
        cc = affinity.translate(cc, 0, ac)
        cc = affinity.rotate(cc, np.degrees(th), origin=(0, 0))
        cuts.append(cc)
    gap = unary_union(cuts).intersection(Point(0, 0).buffer(rr + 2 * m))
    gap = gap.difference(Point(0, 0).buffer(r_in - 0.01))
    if gap.geom_type == "MultiPolygon":
        gap = max(gap.geoms, key=lambda g: g.area if g.centroid.y > 0 and abs(g.centroid.x) < 2 else 0)
    allg = unary_union([affinity.rotate(gap, 360.0 * k / Zr, origin=(0, 0)) for k in range(Zr)])
    g = blank.difference(allg).simplify(0.003)
    return g, dict(r=rr, r_in=r_in, r_root=ac + ci["ra"])


def make_all(P=DEF, ring_od=58.0):
    sun, si = external_gear(P["Zs"], P)
    planet, pi_ = external_gear(P["Zp"], P)
    planet = affinity.rotate(planet, 180.0 / P["Zp"], origin=(0, 0))
    ring, ri = internal_gear(P, ring_od)
    a = P["m"] * (P["Zs"] + P["Zp"]) / 2
    return dict(sun=sun, planet=planet, ring=ring, a=a, si=si, pi=pi_, ri=ri)


def check_mesh(G, P=DEF, n=60):
    """遊星キャリアを回して干渉面積と最小すきまを返す (リング固定)"""
    Zs, Zp, Zr, N = P["Zs"], P["Zp"], P["Zr"], P["N"]
    sun, planet, ring, a = G["sun"], G["planet"], G["ring"], G["a"]
    worst = 0; ms = 9; mr = 9
    for ths in np.linspace(0, 2 * np.pi / Zs * 2, n):
        thc = ths * Zs / (Zs + Zr)
        S = affinity.rotate(sun, np.degrees(ths), origin=(0, 0))
        for k in range(N):
            ang = 2 * np.pi * k / N
            psi = -thc * Zr / Zp
            # 遊星k: 基準姿勢をキャリア角 ang の位置へ (歯の位相は (Zs+Zr)/N 整数条件で一致)
            p = affinity.rotate(planet, np.degrees(psi - ang * Zr / Zp), origin=(0, 0))
            p = affinity.translate(p, 0, a)
            p = affinity.rotate(p, np.degrees(thc + ang), origin=(0, 0))
            worst = max(worst, p.intersection(S).area, p.intersection(ring).area)
            ms = min(ms, p.distance(S)); mr = min(mr, p.distance(ring))
    return worst, ms, mr
