"""設計概要の4節リンク (x前方, z上, 単位mm, 図の原点を胴体原点とする)"""
import numpy as np
A = np.array([50.2, 12.0]); B = np.array([8.2, -45.2])
AC, BD = 54.0, 78.3
# カプラ (下脚) は支給の BottomLegUnit_RIGHT から: C-W 140, C-D 57.0, D-W 95.0
CD = float(np.hypot(28.5, 140.0 - 90.636551984287))
CW = 140.0
DW = float(np.hypot(28.5, 90.636551984287))

def _circ(P, r1, Q, r2, sgn):
    d = np.linalg.norm(Q - P); a = (r1**2 - r2**2 + d**2) / (2 * d)
    h2 = r1**2 - a**2
    if h2 < 0: return None
    e = (Q - P) / d; n = np.array([-e[1], e[0]])
    return P + a * e + sgn * np.sqrt(h2) * n

def solve(thA):
    """thA [rad] (+x から +z へ反時計回り)。C, D, W と rocker角, coupler角を返す"""
    C = A + AC * np.array([np.cos(thA), np.sin(thA)])
    D = _circ(C, CD, B, BD, 1)
    if D is None: return None
    W = _circ(C, CW, D, DW, -1)
    if W is None: return None
    thB = np.arctan2(*(D - B)[::-1]); thCD = np.arctan2(*(D - C)[::-1])
    return dict(C=C, D=D, W=W, thB=thB, thCD=thCD)

def segdist(P, Q, X):
    t = np.clip(np.dot(X - P, Q - P) / np.dot(Q - P, Q - P), 0, 1)
    return np.linalg.norm(P + t * (Q - P) - X)
