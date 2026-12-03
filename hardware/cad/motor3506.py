"""
外注の GM3506 モデル (ref/3506_vendor.stp) を 6 ボディに整理する。

モータ座標 (M): z = モータ軸, 原点 = エンコーダカバーの脚側の面 (下脚との合わせ面) の中心,
                +z がロータ側 (下脚から離れる向き)。x はカバーの配線穴 (r1.5 x2) の向き。
ボディ:
  stator         固定子 (巻線 + ベース + ハブ) を 1 ソリッドに融合
  rotor          ロータ (ベル + ハブ + 磁石 22 個 + 内蔵リング磁石) を融合
  shaft_35       エンコーダ用シャフト (ロータと一緒に回る)
  magnet_6x3     φ6 x 3 の径方向磁石
  AS5048A_board  エンコーダ基板 (部品とランドを全部融合)
  encoder_cover  エンコーダカバー (支給のまま)

支給の下脚ユニット座標 (U) との関係: p_U = (-z_M, y_M, x_M)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cadquery as cq
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.TopTools import TopTools_ListOfShape
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from probe_named import collect

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "..", "ref", "3506_vendor.stp")
AXIS_XY = (-52.42, 12.31)   # 外注モデルでのモータ軸位置 (固定子ベースの中心)
FACE_Z = 31.3               # 外注モデルでのカバー外面 (下脚との合わせ面)

GROUPS = [
    ("stator", lambda n: "/Stator" in n),
    ("rotor", lambda n: "/Rotor" in n or "GM3506:1/Magnet" in n),
    ("shaft_35", lambda n: "シャフト" in n),
    ("magnet_6x3", lambda n: n.startswith("磁石")),
    ("AS5048A_board", lambda n: n.startswith("AS5048A")),
    ("encoder_cover", lambda n: "エンコーダ" in n),
]
COLORS = dict(stator=(0.55, 0.57, 0.6), rotor=(0.15, 0.15, 0.17), shaft_35=(0.75, 0.75, 0.78),
              magnet_6x3=(0.75, 0.2, 0.2), AS5048A_board=(0.1, 0.45, 0.25), encoder_cover=(0.27, 0.39, 0.41))
# 質量 [kg] (GM3506 は約 70 g として固定子とロータに配分。シャフトはアルミ想定)
MASS = dict(stator=0.040, rotor=0.030, shaft_35=0.0024, magnet_6x3=0.0006, AS5048A_board=0.002, encoder_cover=0.004)


def fuse(solids):
    if len(solids) == 1:
        return solids[0]
    args = TopTools_ListOfShape(); tools = TopTools_ListOfShape()
    args.Append(solids[0].wrapped)
    for s in solids[1:]:
        tools.Append(s.wrapped)
    op = BRepAlgoAPI_Fuse(); op.SetArguments(args); op.SetTools(tools); op.SetFuzzyValue(1e-3); op.Build()
    u = ShapeUpgrade_UnifySameDomain(op.Shape(), True, True, True); u.Build()
    return cq.Shape.cast(u.Shape())


def ring_v(r0, r1, z0, z1):
    """外注モデル座標で軸まわりのリング (隙間を埋めるブリッジ用)"""
    w = cq.Workplane("XY").workplane(offset=z0).center(*AXIS_XY).circle(r1).circle(r0).extrude(z1 - z0)
    return w.val()


# 外注モデルには部品間に 0.005 から 1.0 mm の隙間があり, 融合しても 1 ソリッドにならない。
# 実物では圧入されている所なので, 隙間だけを埋めるリングを足して 1 ソリッドにする。
BRIDGES = dict(
    stator=[ring_v(9.9, 11.1, 4.35, 20.2)],   # ハブ (r9.97) と巻線内径 (r11.0), ベース穴 (r10.0) の間
    rotor=[ring_v(5.95, 6.05, 17.4, 19.4)],   # ハブ (r6.0) と上部リング (内径 r6.0) の間
)


def to_motor_frame(s):
    # x_M = x_v - ax, y_M = -(y_v - ay), z_M = FACE_Z - z_v  (x 軸まわり 180 度回転 + 平行移動)
    return s.translate(cq.Vector(-AXIS_XY[0], -AXIS_XY[1], -FACE_Z)).rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 180)


def build():
    parts = collect(VENDOR)
    out = {}
    used = set()
    for key, pred in GROUPS:
        sols = [s for n, s in parts if pred(n)]
        used.update(id(s) for n, s in parts if pred(n))
        out[key] = to_motor_frame(fuse(sols + BRIDGES.get(key, [])))
    left = [n for n, s in parts if id(s) not in used]
    assert not left, left
    return out


def motor_to_unit(s):
    """M 座標 -> 下脚ユニット座標 U  (p_U = (-z_M, y_M, x_M))"""
    from OCP.gp import gp_Trsf, gp_Mat, gp_XYZ
    t = gp_Trsf()
    t.SetValues(0, 0, -1, 0,
                0, 1, 0, 0,
                1, 0, 0, 0)
    return cq.Shape.cast(s.wrapped.Moved(cq.Location(t).wrapped))


if __name__ == "__main__":
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    m = build()
    asm = cq.Assembly(name="GM3506_clean")
    for k, s in m.items():
        b = s.BoundingBox()
        print(f"{k:14s} valid={s.isValid()} solids={len(s.Solids())} vol={s.Volume():8.1f} z=({b.zmin:6.2f},{b.zmax:6.2f}) r={max(b.xmax, -b.xmin):.2f}")
        asm.add(cq.Workplane().add(s), name=k, color=cq.Color(*COLORS[k], 1))
    asm.save(os.path.join(out_dir, "GM3506_clean.step"))
