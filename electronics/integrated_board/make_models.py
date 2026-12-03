"""KiCad の標準ライブラリに無い 3D モデルを簡単な形で作る (見た目の確認用)
座標は KiCad のモデル座標 (y はフットプリントの上向き = -y_fp), 単位 mm"""
import os
import cadquery as cq

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3dmodels")
C = dict(white=cq.Color(0.93, 0.92, 0.88), black=cq.Color(0.12, 0.12, 0.12), metal=cq.Color(0.78, 0.78, 0.76),
         gold=cq.Color(0.85, 0.7, 0.3), yellow=cq.Color(0.95, 0.75, 0.1), dark=cq.Color(0.25, 0.22, 0.1))


def box(x0, x1, yfp0, yfp1, z0, z1):
    """フットプリント座標の範囲で箱"""
    y0, y1 = -yfp1, -yfp0
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def save(name, parts):
    a = cq.Assembly()
    for i, (shape, col) in enumerate(parts):
        a.add(shape, name=f"p{i}", color=C[col])
    a.save(os.path.join(OUT, name + ".step"), exportType="STEP")


def jst_sh(n):
    w = (n - 1) * 1.0 + 3.0
    x0, x1 = -w / 2 - 0.05, w / 2 + 0.05
    body = box(x0, x1, -1.73, 2.62, 0, 2.95)
    body = body.cut(box(x0 + 0.9, x1 - 0.9, 0.6, 2.7, 0.5, 2.45))          # 差し込み口 (前が +y_fp)
    pins = [box(-(n - 1) / 2 + k - 0.15, -(n - 1) / 2 + k + 0.15, -2.4, -1.6, 0, 0.6) for k in range(n)]
    tabs = [box(s * (w / 2 + 0.05) - 0.6, s * (w / 2 + 0.05) + 0.6, 1.3, 2.45, 0, 1.8) for s in (-1, 1)]
    save(f"JST_SH_SM{n:02d}B-SRSS-TB_1x{n:02d}-1MP_P1.00mm_Horizontal",
         [(body, "white")] + [(p, "metal") for p in pins] + [(t, "metal") for t in tabs])


def xt60():
    body = box(-4.2, 11.4, -16.4, -2.15, 0, 8.3)
    body = body.edges("|Y").fillet(1.0)
    base = box(-3.2, 10.4, -2.15, 1.9, 0, 6.0)
    hole = box(-2.8, 10.0, -16.5, -12.0, 1.2, 7.1)
    body = body.cut(hole)
    pin1 = cq.Workplane("XY").cylinder(5.0, 1.7, direct=(0, 1, 0)).translate((0.0, 14.0, 4.15))
    pin2 = cq.Workplane("XY").cylinder(5.0, 1.7, direct=(0, 1, 0)).translate((7.2, 14.0, 4.15))
    save("AMASS_XT60PW-M_1x02_P7.20mm_Horizontal", [(body, "yellow"), (base, "yellow"), (pin1, "gold"), (pin2, "gold")])


def powerpak():
    body = box(-2.45, 2.45, -2.95, 2.95, 0.05, 1.0)
    body = cq.Workplane("XY").box(5.0, 5.9, 0.95, centered=False).translate((-2.5, -2.95, 0.05))
    leads = [box(-3.1, -2.4, y - 0.2, y + 0.2, 0, 0.25) for y in (-1.905, -0.635, 0.635, 1.905)]
    tab = box(0.5, 3.1, -2.0, 2.0, 0, 0.2)
    save("PowerPAK_SO-8_Single", [(body, "black")] + [(l, "metal") for l in leads] + [(tab, "metal")])


def nano2():
    body = box(-2.2, 2.2, -1.3, 1.3, 0, 2.6)
    caps = [box(s * 3.05 - 0.85, s * 3.05 + 0.85, -1.35, 1.35, 0, 2.7) for s in (-1, 1)]
    save("Fuse_Littelfuse-NANO2-451_453", [(body, "white")] + [(c, "metal") for c in caps])


def vh2():
    """JST B2P-VH (縦, 2P, 3.96 mm, 高さ 9.4)"""
    body = box(-2.0, 5.96, -3.75, 4.85, 0, 9.4)
    body = body.cut(box(-1.3, 5.26, -2.9, 3.4, 2.0, 9.5))
    ramp = box(0.3, 3.66, 4.85, 5.6, 6.0, 9.0)
    pins = [box(x - 0.57, x + 0.57, -0.57, 0.57, 0, 8.6) for x in (0.0, 3.96)]
    save("JST_VH_B2P-VH_1x02_P3.96mm_Vertical", [(body, "white"), (ramp, "white")] + [(p, "metal") for p in pins])


def swpa6045():
    core = cq.Workplane("XY").box(6.0, 6.0, 4.5, centered=False).translate((-3.0, -3.0, 0))
    core = core.edges("|Z").fillet(0.8)
    save("L_Sunlord_SWPA6045S", [(core, "black")])


def abm3():
    """Abracon ABM3 (5.0 x 3.2 x 1.1, 金属のふた)"""
    base = box(-2.5, 2.5, -1.6, 1.6, 0, 0.45)
    lid = box(-2.3, 2.3, -1.4, 1.4, 0.45, 1.1)
    pads = [box(s * 1.85 - 0.6, s * 1.85 + 0.6, -1.0, 1.0, 0, 0.05) for s in (-1, 1)]
    save("Crystal_SMD_Abracon_ABM3-2Pin_5.0x3.2mm_HandSoldering", [(base, "white"), (lid, "metal")] + [(p, "gold") for p in pads])


if __name__ == "__main__":
    abm3(); vh2(); swpa6045()
    os.makedirs(OUT, exist_ok=True)
    for n in (3, 4, 8): jst_sh(n)
    xt60(); powerpak(); nano2()
    print(sorted(os.listdir(OUT)))
