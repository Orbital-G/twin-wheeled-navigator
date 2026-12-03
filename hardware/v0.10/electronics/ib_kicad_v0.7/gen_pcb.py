"""parts.py から基板 (.kicad_pcb) を作る: 外形, 穴, 部品の配置, ネット。配線はまだ"""
import os, sys, math
import pcbnew
from parts import PARTS

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, RC = 68.5, 54.76, 2.8
OX, OY = 100.0, 100.0
FPDIR = "/usr/share/kicad/footprints"
M = pcbnew.FromMM


def XY(u, v):
    return OX + u, OY + (H - v)


# ref: (u, v, rot)  u は前向き, v は左向き (上から見た図で v が上)。中心は部品の本体 (Fab) の中心
PL = {
    "J1": (26.0, 8.0, 180), "J3": (11.6, 4.6, 0), "J2": (46.7, 50.15, 90),
    "Q1": (38.0, 4.5, 180), "Q2": (44.0, 4.5, 0), "D2": (31.5, 45.6, 0), "R3": (50.7, 10.1, 0),
    "F2": (9.55, 10.45, 0), "F1": (45.05, 44.05, 0), "U1": (51.5, 15.5, 90), "C3": (57.6, 5.0, 0),
    "C4": (11.2, 13.6, 0), "C5": (40.2, 44.05, 0),
    # 電源スイッチのゲートまわり
    "R1": (41.6, 9.4, 0), "C1": (41.6, 11.4, 0), "D1": (46.0, 9.6, 0), "R2": (48.6, 12.7, 0),
    # ラッチ (EN 側)
    "Q3": (56.2, 10.3, 0), "D5": (60.8, 10.3, 0), "D3": (56.2, 13.2, 0), "D4": (60.8, 13.2, 0),
    "R5": (56.2, 15.8, 0), "R6": (60.8, 15.8, 0), "R7": (56.2, 18.1, 0), "R8": (60.8, 18.1, 0),
    # ラッチ (Pi 側: KILL と PWR_BTN)
    "Q4": (53.6, 30.4, 0), "D6": (57.8, 30.4, 0), "C6": (61.8, 30.4, 0),
    "R9": (53.6, 32.8, 0), "R10": (57.8, 32.8, 0), "R11": (61.8, 32.8, 0),
    "R12": (53.6, 35.0, 0), "R13": (57.8, 35.0, 0), "C7": (61.8, 35.0, 0),
    # INA226 まわり
    "C2": (48.6, 15.4, 90), "R4": (48.6, 18.0, 0),
    # 5 V
    "C8": (6.8, 20.6, 0), "C9": (10.8, 20.6, 0), "F3": (15.2, 20.6, 0),
    "R14": (6.2, 23.0, 0), "R15": (8.6, 23.0, 0), "U2": (12.0, 22.9, 0), "C10": (15.6, 23.0, 0),
    "L1": (12.0, 27.4, 0), "R16": (6.6, 26.0, 0), "R17": (6.6, 28.2, 0),
    "C11": (17.2, 26.0, 90), "C12": (17.2, 29.6, 90),
    # USB ハブ (CH334H は JLC が付ける。熱が IMU に伝わらないよう IMU の外, 旧 U3 の場所)
    "U3": (54.0, 24.0, 0), "Y1": (54.0, 19.6, 0), "C14": (54.0, 28.4, 0), "C15": (50.6, 28.4, 0),
    "C13": (49.6, 24.0, 90), "C16": (51.0, 19.6, 0), "C17": (58.2, 24.0, 90),
    "U4": (20.5, 47.5, 0),
    # コネクタ
    "J4": (66.0, 21.0, 90), "J5": (29.0, 52.6, 180), "J7": (20.0, 52.6, 180), "J9": (12.5, 52.6, 180),
    "J8": (43.0, 14.7, 0), "J6": (36.8, 10.6, 0), "J11": (48.6, 33.0, 0),
    "TP1": (54.0, 45.0, 0), "TP2": (57.0, 45.0, 0),
    # v0.7: 緊急停止 (Q5 は VSYS の近く, 右の空き), スイッチのコネクタ (電源とキャリブは後ろの辺, 緊急停止は前の辺)
    "Q5": (48.6, 24.5, 90), "D9": (45.4, 20.6, 90), "R20": (45.6, 28.6, 0), "C13": (52.2, 28.6, 0),
    "R21": (52.6, 20.8, 90), "Q6": (60.0, 30.4, 0), "R22": (63.0, 30.4, 90), "R23": (58.0, 27.6, 0), "R24": (62.4, 46.2, 0),
    "J14": (66.0, 39.6, 90), "J12": (2.8, 30.6, 90), "J13": (2.8, 23.2, 90), "R25": (6.4, 31.6, 0),
    "D7": (3.0, 43.6, 0), "R18": (6.2, 43.6, 0), "D8": (3.0, 46.2, 0), "R19": (6.2, 46.2, 0),
}
PIN1 = (10.12, 39.15)           # v0.6: J10 (箱型ヘッダ) の 1 番ピン
J10_ROT = 90


def outline(board):
    def seg(a, b):
        s = pcbnew.PCB_SHAPE(board); s.SetShape(pcbnew.SHAPE_T_SEGMENT)
        s.SetStart(pcbnew.VECTOR2I(M(a[0]), M(a[1]))); s.SetEnd(pcbnew.VECTOR2I(M(b[0]), M(b[1])))
        s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(M(0.1)); board.Add(s)

    def arc(c, start, ang):
        s = pcbnew.PCB_SHAPE(board); s.SetShape(pcbnew.SHAPE_T_ARC)
        s.SetCenter(pcbnew.VECTOR2I(M(c[0]), M(c[1]))); s.SetStart(pcbnew.VECTOR2I(M(start[0]), M(start[1])))
        s.SetArcAngleAndEnd(pcbnew.EDA_ANGLE(ang, pcbnew.DEGREES_T), True)
        s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(M(0.1)); board.Add(s)
    x0, y0, x1, y1 = OX, OY, OX + W, OY + H
    seg((x0 + RC, y0), (x1 - RC, y0)); seg((x1, y0 + RC), (x1, y1 - RC))
    seg((x1 - RC, y1), (x0 + RC, y1)); seg((x0, y1 - RC), (x0, y0 + RC))
    arc((x1 - RC, y0 + RC), (x1 - RC, y0), 90); arc((x1 - RC, y1 - RC), (x1, y1 - RC), 90)
    arc((x0 + RC, y1 - RC), (x0 + RC, y1), 90); arc((x0 + RC, y0 + RC), (x0, y0 + RC), 90)


def load_fp(fpid):
    lib, name = fpid.split(":")
    d = os.path.join(HERE, "TWR.pretty") if lib == "TWR" else f"{FPDIR}/{lib}.pretty"
    fp = pcbnew.FootprintLoad(d, name)
    if fp is None: raise SystemExit("no footprint " + fpid)
    models = [m for m in fp.Models()]
    fp.Models().clear()
    for m in models:
        fp.Models().push_back(m)
    for i, m in enumerate(models):
        f = m.m_Filename.replace("${KICAD6_3DMODEL_DIR}", "/usr/share/kicad/3dmodels").replace("${KICAD7_3DMODEL_DIR}", "/usr/share/kicad/3dmodels")
        base = os.path.splitext(os.path.basename(f))[0]
        if not (os.path.exists(f) or os.path.exists(os.path.splitext(f)[0] + ".step")):
            if os.path.exists(os.path.join(HERE, "3dmodels", base + ".step")):
                m.m_Filename = "${KIPRJMOD}/3dmodels/" + base + ".step"
                fp.Models().clear()
                for k, mm in enumerate(models): fp.Models().push_back(m if k == i else mm)
            else:
                print("3D モデルなし:", f)
    return fp


def fab_center(fp):
    xs, ys = [], []
    for g in fp.GraphicalItems():
        if g.GetLayer() == pcbnew.F_Fab and g.GetClass() != "PCB_TEXT" and g.GetClass() != "FP_TEXT":
            b = g.GetBoundingBox(); xs += [b.GetLeft(), b.GetRight()]; ys += [b.GetTop(), b.GetBottom()]
    if not xs:
        b = fp.GetBoundingBox(False, False); return b.GetCenter()
    return pcbnew.VECTOR2I(int((min(xs) + max(xs)) / 2), int((min(ys) + max(ys)) / 2))


def crt_rect(fp):
    xs, ys = [], []
    for g in fp.GraphicalItems():
        if g.GetLayer() == pcbnew.F_CrtYd:
            b = g.GetBoundingBox(); xs += [b.GetLeft(), b.GetRight()]; ys += [b.GetTop(), b.GetBottom()]
    if not xs:
        b = fp.GetBoundingBox(False, False); xs = [b.GetLeft(), b.GetRight()]; ys = [b.GetTop(), b.GetBottom()]
    return [pcbnew.ToMM(min(xs)), pcbnew.ToMM(min(ys)), pcbnew.ToMM(max(xs)), pcbnew.ToMM(max(ys))]


def pad_rect(fp):
    xs, ys = [], []
    for pd in fp.Pads():
        b = pd.GetBoundingBox(); xs += [b.GetLeft(), b.GetRight()]; ys += [b.GetTop(), b.GetBottom()]
    return [pcbnew.ToMM(min(xs)), pcbnew.ToMM(min(ys)), pcbnew.ToMM(max(xs)), pcbnew.ToMM(max(ys))]


def inter(a, b, g=0.0):
    return a[0] < b[2] + g and b[0] < a[2] + g and a[1] < b[3] + g and b[1] < a[3] + g


EDGE = {"J1", "J4", "J9", "J12", "J13", "J14"}
FIXED_ORDER = ["J10", "J1", "J2", "J3", "J4", "J9", "J11", "J12", "J13", "J14", "C3", "Q1", "Q2", "Q5", "L1",
               "R3", "D2", "U1", "U2", "F1", "F2"]
# IMU モジュールの下は空けておく (スペーサ 3 mm の上に載る)
IMU_OK = set()        # v0.7: J11 は PH の縦型 (高さ 6) なので IMU の下に置かない
KEEPOUT = [[OX + 20.0, OY + H - 33.5, OX + 43.4, OY + H - 17.7]]
# v0.9 の押さえ (幅 6, 4 隅の穴から側壁へ) の下は部品を置かない: 穴 (u 3.29 / 65.21) の左右 3.3, 縁から v 6.9 まで
for _u in (3.29, 65.21):
    KEEPOUT.append([OX + _u - 3.3, OY, OX + _u + 3.3, OY + 6.9])
    KEEPOUT.append([OX + _u - 3.3, OY + H - 6.9, OX + _u + 3.3, OY + H])


def build():
    board = pcbnew.BOARD()
    board.SetCopperLayerCount(2)
    outline(board)
    nets = {}

    def net(name):
        if name not in nets:
            n = pcbnew.NETINFO_ITEM(board, name); board.Add(n); nets[name] = n
        return nets[name]

    placed = []           # (ref, rect)
    for x, y in [XY(*p["uv"]) for p in PARTS if p["ref"].startswith("H")]:
        placed.append(("hole", [x - 3.1, y - 3.1, x + 3.1, y + 3.1]))
    order = FIXED_ORDER + [p["ref"] for p in PARTS if p["ref"] not in FIXED_ORDER]
    byref = {p["ref"]: p for p in PARTS}
    moved = {}
    for ref in order:
        p = byref[ref]
        fpid = p["fp"]
        fp = load_fp(fpid)
        fp.SetReference(ref); fp.SetValue(p["val"])
        fp.SetFPID(pcbnew.LIB_ID(*p["fp"].split(":")))
        board.Add(fp)
        if ref == "J10":
            # v0.6: Pi 4 へは 40 ピンのリボン線。箱型ヘッダ (1 番どうしでつながる) を上の長辺ぞいに置く
            fp.SetOrientationDegrees(J10_ROT)
            x, y = XY(*PIN1); fp.SetPosition(pcbnew.VECTOR2I(M(x), M(y)))
            placed.append((ref, crt_rect(fp)))
        elif ref.startswith("H"):
            x, y = XY(*p["uv"]); fp.SetPosition(pcbnew.VECTOR2I(M(x), M(y)))
        else:
            u, v, rot = PL[ref]
            fp.SetOrientationDegrees(rot)
            fp.SetPosition(pcbnew.VECTOR2I(0, 0))
            c = fab_center(fp)
            x0, y0 = XY(u, v)
            base = (M(x0) - c.x, M(y0) - c.y)
            best = None
            cands = sorted(((dx * 0.25, dy * 0.25) for dx in range(-60, 61) for dy in range(-60, 61)),
                           key=lambda d: d[0] ** 2 + d[1] ** 2)
            for dx, dy in cands:
                fp.SetPosition(pcbnew.VECTOR2I(base[0] + M(dx), base[1] + M(dy)))
                r = crt_rect(fp); pr = pad_rect(fp)
                if ref in EDGE:
                    okedge = pr[0] > OX + 0.35 and pr[1] > OY + 0.35 and pr[2] < OX + W - 0.35 and pr[3] < OY + H - 0.35
                else:
                    okedge = r[0] > OX + 0.2 and r[1] > OY + 0.2 and r[2] < OX + W - 0.2 and r[3] < OY + H - 0.2
                if not okedge: continue
                if any(inter(r, q) for _, q in placed): continue
                if ref not in IMU_OK and any(inter(r, k) for k in KEEPOUT): continue
                best = (dx, dy); break
            if best is None:
                print("!! no place for", ref); best = (0, 0)
            fp.SetPosition(pcbnew.VECTOR2I(base[0] + M(best[0]), base[1] + M(best[1])))
            placed.append((ref, crt_rect(fp)))
            if best != (0, 0): moved[ref] = best
        for pad in fp.Pads():
            n = p["nets"].get(pad.GetNumber())
            if n: pad.SetNet(net(n))
        fp.Reference().SetTextSize(pcbnew.VECTOR2I(M(0.8), M(0.8))); fp.Reference().SetTextThickness(M(0.12))
    print("moved (mm):", {k: (round(v[0], 2), round(-v[1], 2)) for k, v in moved.items()})
    t = pcbnew.PCB_TEXT(board); t.SetText("TWR IB v0.7"); t.SetLayer(pcbnew.F_SilkS)
    t.SetPosition(pcbnew.VECTOR2I(M(OX + 34), M(OY + H - 47))); t.SetTextSize(pcbnew.VECTOR2I(M(1.2), M(1.2)))
    board.Add(t)
    out = os.path.join(HERE, "twr_ib.kicad_pcb")
    pcbnew.SaveBoard(out, board)
    # 確認: Pi の 1, 2, 3 番の位置
    b2 = pcbnew.LoadBoard(out)
    j10 = b2.FindFootprintByReference("J10")
    for pad in j10.Pads():
        if pad.GetNumber() in ("1", "2", "3"):
            q = pad.GetPosition(); print("J10 pad", pad.GetNumber(), "u=%.2f v=%.2f" % (pcbnew.ToMM(q.x) - OX, H - (pcbnew.ToMM(q.y) - OY)))
    print("wrote", out, "footprints", len(list(b2.GetFootprints())), "nets", len(nets))


if __name__ == "__main__":
    build()
