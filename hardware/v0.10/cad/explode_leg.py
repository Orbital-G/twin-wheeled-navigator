"""脚の分解図: 胴体を置いたまま, 右脚の部品を胴体から外へ (-y) 順に並べる。インサート, ねじ, 軸受も入れる。
アクチュエータは箱の上から入れるので, 上に持ち上げて描く。左脚は鏡像。
出力: <OUT>/exploded/leg_exploded.png, leg_exploded.step
使い方: MUJOCO_GL=egl python3 explode_leg.py ../out9_nospring
"""
import os, sys, json, re
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, trimesh, cadquery as cq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import layout4 as LY
from ver import VERSION
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]

OUT = sys.argv[1]
EDIR = f"{OUT}/exploded"; os.makedirs(EDIR, exist_ok=True)
D = json.load(open(f"{OUT}/model_data.json"))

# ---- 立ち姿勢 (views4 と同じ) ----
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"').replace('<freejoint name="root"/>', '')
xml = re.sub(r'<body name="base" pos="0 0 ([0-9.]+)"', lambda g: f'<body name="base" pos="0 0 {float(g.group(1)) + 0.15}"', xml)
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
jh = {s: m.joint(f"hip_{s}").qposadr[0] for s in "RL"}
q = np.radians(-45.0) - LY.TH_A_REF
for _ in range(6000):
    for k, s in enumerate("RL"):
        d.ctrl[k] = np.clip(40 * (q - d.qpos[jh[s]]) - 1.0 * d.qvel[m.joint(f"hip_{s}").dofadr[0]], -1.2, 1.2)
    mujoco.mj_step(m, d)

COL = dict(ins_="#c8a040", act_ins="#c8a040", unit_Insert="#c8a040", body_box="#b8c0c8", body_lid="#d0d6dc", act_shell="#8d96a0",
           act_motor="#4d555e", act_bearing="#555555", act_="#5b8fd1", crank="#d4572a", rod_end="#c8c8c8", rod_M3="#b0b0b0",
           bolt="#7a7f86", spacer="#e0a020", outer_plate="#9aa3ad", post="#9aa3ad", hip_encoder_cap="#5b7d84", AS5048A_hip="#1a6b3c",
           unit_bottom="#44636a", unit_encoder="#5b7d84", unit_C="#333333", unit_phi6="#999999", m3506_stator="#8c9197",
           m3506_rotor="#26262b", m3506_AS5048A="#1a6b3c", m3506_shaft="#bbbbbb", m3506_magnet="#c03030", wheel_tpu="#2f2f34",
           battery="#e8b860", MKS="#6fb48a", RPi="#5a9ad0", PWR="#8a6cc0", FP_="#3f6f50", Pi_shelf="#e07a2a", IB_bracket="#e07a2a")
def color(nm):
    for k, v in COL.items():
        if nm.startswith(k): return v
    return "#9aa0a6"

parts = {}
for link, nm, mat, g in D["report"]:
    mesh = trimesh.load(f"{OUT}/parts_stl/{nm}.stl")
    bid = m.body(link).id
    v = mesh.vertices @ d.xmat[bid].reshape(3, 3).T + d.xpos[bid] * 1000
    parts[nm] = (v, mesh.faces, link)
zmin = min(v[:, 2].min() for nm, (v, f, l) in parts.items() if nm.startswith("wheel_tpu"))
parts = {nm: (v - np.array([0, 0, zmin]), f, l) for nm, (v, f, l) in parts.items()}

# 手前の側壁 (右, -y) を切り出す。あとで半透明で重ねて, 胴体の中が見えるようにする
_bv, _bf, _bl = parts["body_box"]
_bm = trimesh.Trimesh(_bv, _bf, process=True)
YCUT = _bv[:, 1].min() + 2.5 + 0.05                      # 側壁の厚さ 2.5 (外面 -55, 内面 -52.5) の少し内側
_wall = trimesh.intersections.slice_mesh_plane(_bm, (0, -1, 0), (0, YCUT, 0), cap=True)
_rest = trimesh.intersections.slice_mesh_plane(_bm, (0, 1, 0), (0, YCUT, 0), cap=True)
parts["body_box"] = (np.asarray(_rest.vertices), np.asarray(_rest.faces), _bl)
WALL = (np.asarray(_wall.vertices), np.asarray(_wall.faces))
WALL_ALPHA = 0.30
print("側壁を切り出した: y <", round(YCUT, 2), "面", len(_wall.faces))

# ---- 右脚 (-y 側) の分解: (番号, 表示名, 名前の先頭 (右の部品, 末尾 _R), 動かす量 (x, y, z)) ----
R = "_R"
G = [
    ("1", "アクチュエータ 5010 + 5:1 (箱の上から入れる)\n      M3 インサート: リングキャップ 4+4, 出力ハブの端面 4", ("act_",), (0, 0, 150)),
    ("2", "M3x8 ボタンヘッド x4 (箱の外から → アクチュエータの取付フランジのインサート ①)", ("bolt_flange_M3",), (0, -32, 0)),
    ("3", "M3 インサート x3 (箱の側壁: P1, P2, B 軸 ②③)", ("ins_M3_P1", "ins_M3_P2", "ins_M3_B"), (0, -52, 0)),
    ("4", "下脚ユニット (支給品): 下脚, 軸受 673ZZ / 676ZZ, φ6 軸, M2 インサート", ("unit_",), (0, -95, 0)),
    ("5", "B 軸のスペーサと M3x35 (外側プレート → 側壁のインサート)", ("spacer_B", "bolt_B"), (0, -140, 0)),
    ("6", "クランク (出力ハブの端面に M3x10 x4 ⑥)", ("crank",), (0, -178, 0)),
    ("7", "ロッカ: M3 ロッドと ロッドエンド x2, D 軸の M3 ボルト", ("rod_", "bolt_D"), (0, -215, 0)),
    ("8", "外側プレートの支柱 P1, P2 (M3x35 で側壁のインサートへ)", ("post_P",), (0, -258, 0)),
    ("9", "外側プレート + M2 インサート x3 (エンコーダのカバー用)", ("outer_plate", "ins_M2_enc"), (0, -296, 0)),
    ("10", "股関節のエンコーダ AS5048A とカバー (M2 x3)", ("hip_encoder_cap", "AS5048A_hip"), (0, -334, 0)),
    ("11", "車輪: GM3506 + AS5048A + TPU ホイール", ("m3506_", "wheel_tpu"), (0, -390, 0)),
]
assign = {}
for i, (no, lab, pre, off) in enumerate(G):
    for nm in parts:
        if nm.endswith(R) and nm.startswith(pre) and nm not in assign:
            assign[nm] = i
left_out = [nm for nm in parts if nm.endswith(R) and nm not in assign and not nm.startswith(("body_", "ins_M3_lid"))]
print("右側で分解に入れていない部品:", left_out)

items = []    # (名前, 頂点, 面, 群)
for nm, (v, f, l) in parts.items():
    gi = assign.get(nm)
    if nm.startswith("body_lid"):
        continue                                   # 蓋は外して描く (中の電装が見える)
    off = np.array(G[gi][3], float) if gi is not None else np.zeros(3)
    items.append((nm, v + off, f, gi))

allv = np.concatenate([v for _, v, _, _ in items] + [WALL[0]])
lo, hi = allv.min(0), allv.max(0); ctr = (lo + hi) / 2

# ---- MuJoCo の正投影で描く (views4 と同じ描き方)。側壁なしと側壁だけを別に描いて重ねる ----
cdir = np.array([0.55, -0.68, 0.48]); cdir /= np.linalg.norm(cdir)          # 右前上から
ex = np.cross([0, 0, 1], cdir); ex /= np.linalg.norm(ex); ey = np.cross(cdir, ex)
pv = np.stack([(allv - ctr) @ ex, (allv - ctr) @ ey], 1)
EXT = 1.06 * 2 * np.abs(pv).max()
SZ = 3000


def render(its):
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth = SZ; spec.visual.global_.offheight = SZ
    spec.visual.headlight.ambient = [0.32] * 3; spec.visual.headlight.diffuse = [0.30] * 3; spec.visual.headlight.specular = [0.0] * 3
    spec.visual.quality.offsamples = 8
    for i, (nm, v, f, gi) in enumerate(its):
        mh = spec.add_mesh(name=f"m{i}"); mh.uservert = (v / 1000).flatten().tolist(); mh.userface = f.flatten().tolist()
        mh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        c = color(nm); rgb_ = [int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        mat = spec.add_material(name=f"c{i}"); mat.rgba = rgb_ + [1]; mat.specular = 0.05; mat.shininess = 0.1
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", material=f"c{i}", contype=0, conaffinity=0)
    for dv, dif in (([-0.35, 0.45, -0.82], 0.32), ([0.6, -0.3, -0.4], 0.14)):
        lt = spec.worldbody.add_light(); lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        lt.dir = dv; lt.diffuse = [dif] * 3; lt.specular = [0] * 3; lt.castshadow = False
    R_ = np.stack([ex, ey, cdir], 1); qq = np.zeros(4); mujoco.mju_mat2Quat(qq, R_.flatten())
    cam = spec.worldbody.add_camera(name="c"); cam.pos = (ctr / 1000 + cdir * 1.5).tolist(); cam.quat = qq.tolist()
    cam.proj = mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC; cam.fovy = EXT / 1000
    model = spec.compile(); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, SZ, SZ)
    r.update_scene(data, camera="c"); rgb = r.render().astype(float)
    r.enable_depth_rendering(); r.update_scene(data, camera="c"); dep = r.render().copy(); r.disable_depth_rendering()
    r.enable_segmentation_rendering(); r.update_scene(data, camera="c"); seg = r.render()[..., 0].copy(); r.disable_segmentation_rendering()
    r.close()
    bg = seg < 0
    edge = np.zeros_like(bg)
    for a_ in (0, 1):
        ds = np.diff(seg, axis=a_) != 0; dd = np.abs(np.diff(dep, axis=a_)) > 0.004
        e = ds | dd
        if a_ == 0: edge[1:] |= e; edge[:-1] |= e
        else: edge[:, 1:] |= e; edge[:, :-1] |= e
    return rgb, dep, bg, edge


rgb, dep, bg, edge = render(items)
rgb[bg] = 255
edge &= ~bg
rgb[edge] = rgb[edge] * 0.3 + 40 * 0.7
# 側壁: 手前にある所だけ半透明で重ね, 輪郭と穴の縁は濃く描く
wr, wd, wbg, wedge = render([("body_box", WALL[0], WALL[1], None)])
front = ~wbg & (bg | (wd < dep - 1e-4))
rgb[front] = rgb[front] * (1 - WALL_ALPHA) + wr[front] * WALL_ALPHA
we = wedge & front
rgb[we] = rgb[we] * 0.45 + 70 * 0.55
img = np.asarray(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((SZ // 2, SZ // 2), Image.LANCZOS))

def to_img(p):
    return np.array([(np.asarray(p) - ctr) @ ex, (np.asarray(p) - ctr) @ ey])

fig, ax = plt.subplots(figsize=(17, 13))
h = EXT / 2
ax.imshow(img, extent=(-h, h, -h, h), interpolation="lanczos")
# 番号の札と, 分解の向きの線
for i, (no, lab, pre, off) in enumerate(G):
    vs = [v for nm, v, f, gi in items if gi == i]
    if not vs: continue
    vv = np.concatenate(vs); c = (vv.min(0) + vv.max(0)) / 2
    p = to_img(c); q0 = to_img(c - np.array(off, float))
    if i > 0:
        ax.plot([q0[0], p[0]], [q0[1], p[1]], color="#e8590c", lw=0.8, ls=(0, (3, 3)), zorder=2)
    top = to_img(vv[np.argmax(vv @ ey)])
    tx, ty = top[0], top[1] + 12
    ax.annotate(no, (top[0], top[1]), (tx, ty), ha="center", va="bottom", fontsize=12, weight="bold", color="w",
                bbox=dict(boxstyle="circle,pad=0.25", fc="#e8590c", ec="none"),
                arrowprops=dict(arrowstyle="-", color="#e8590c", lw=0.8), zorder=5)
txt = "\n".join(f"{no:>2}  {lab}" for no, lab, pre, off in G)
ax.text(1.0, 0.98, txt, transform=ax.transAxes, ha="left", va="top", fontsize=11, linespacing=1.55, color="#1d2a38")
ax.set_xlim(-h, h); ax.set_ylim(-h, h); ax.set_aspect("equal"); ax.axis("off")
fig.text(0.01, 0.985, f"Twin-Wheeled Robot {VERSION}  右脚の分解図 (胴体から外へ順に並べた。左脚は鏡像。蓋は外し, 手前の側壁は半透明で描いた)\n"
             "真ちゅう色 = 熱圧入インサート, 灰 = ねじ。破線は組む向き", fontsize=14, ha="left", va="top")
plt.subplots_adjust(left=0.0, right=0.62, top=0.93, bottom=0.01)
fig.savefig(f"{EDIR}/leg_exploded.png", dpi=110, facecolor="w")
from PIL import ImageChops
_im = Image.open(f"{EDIR}/leg_exploded.png").convert("RGB")
_b = ImageChops.difference(_im, Image.new("RGB", _im.size, (255, 255, 255))).getbbox()
_im.crop((max(_b[0] - 30, 0), max(_b[1] - 30, 0), min(_b[2] + 30, _im.width), min(_b[3] + 30, _im.height))).save(f"{EDIR}/leg_exploded.png")
print("saved", f"{EDIR}/leg_exploded.png")

# ---- 分解 STEP (右脚の部品だけ, 分解した位置で。胴体座標 R, mm) ----
import gears as GR, actuator as ACT
from linkage import A as A_
gp = GR.make_all(ring_od=ACT.P["shell_od"]); act_parts, _ = ACT.build(gp)
shapes = {}
for nm, sh, mat in act_parts:
    shapes[f"act_{nm}_R"] = sh.rotate((0, 0, 0), (1, 0, 0), -90).translate((A_[0], LY.YA, A_[1]))
for nm, sh, mat, link in LY.lower_leg_parts() + LY.upper_leg_parts():
    shapes[f"{nm}_R"] = sh
for nm, sh, mat, link in LY.body_insert_parts():
    shapes[nm] = sh
asm = cq.Assembly(name="right_leg_exploded")
miss = []
for nm, gi in assign.items():
    if nm not in shapes: miss.append(nm); continue
    c = color(nm)
    asm.add(shapes[nm].rotate((0, 0, 0), (0, 0, 1), 180).translate(tuple(G[gi][3])), name=nm,
            color=cq.Color(*[int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)], 1))
asm.save(f"{EDIR}/leg_exploded.step")
print("step ok, missing:", miss)
