"""全体の正面図, 平面図, 側面図, 斜め (等角) 図を書き出す (毎回の納品で必ず出す)

MuJoCo の EGL オフスクリーン描画で, 正投影カメラ + 部品ごとの色 + 輪郭線で描く。
姿勢は立ち姿勢 (クランク角 -45deg, q=0), 車輪の接地点が z=0。蓋は付けた状態。
出力: <OUT>/views/{front,top,side,iso}.png と三面図をまとめた sheet_third_angle.png
使い方: MUJOCO_GL=egl python3 -I views4.py ../out4_nospring "バネなし"
"""
import os, sys, json, re
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, trimesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import layout4 as LY
from ver import VERSION
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]

OUT = sys.argv[1]
LABEL = sys.argv[2] if len(sys.argv) > 2 else ""
VDIR = f"{OUT}/views"; os.makedirs(VDIR, exist_ok=True)
D = json.load(open(f"{OUT}/model_data.json"))

# ---- 1. 立ち姿勢の順運動学 (ループは等式拘束で閉じているので PD で少し回して落ち着かせる) ----
xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"').replace('<freejoint name="root"/>', '')
xml = re.sub(r'<body name="base" pos="0 0 ([0-9.]+)"', lambda g: f'<body name="base" pos="0 0 {float(g.group(1)) + 0.15}"', xml)
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
jh = {s: m.joint(f"hip_{s}").qposadr[0] for s in "RL"}
q = np.radians(-45.0) - LY.TH_A_REF
for _ in range(6000):
    for k, s in enumerate("RL"):
        d.ctrl[k] = np.clip(40 * (q - d.qpos[jh[s]]) - 1.0 * d.qvel[m.joint(f"hip_{s}").dofadr[0]], -1.2, 1.2)
    mujoco.mj_step(m, d)

import palette
COL = dict(act_ins="#c8a040") | palette.ELEC | dict(body_box="#b8c0c8", body_lid="#d0d6dc", act_shell="#8d96a0", act_motor="#4d555e", battery="#e8b860", MKS="#6fb48a", RPi="#5a9ad0",
           DCDC="#c06070", crank="#d4572a", rocker="#e0a020", outer_plate="#9aa3ad", post="#9aa3ad", AS5048="#2e8b57", unit_bottom="#44636a",
           unit_encoder="#5b7d84", unit_C="#333333", unit_phi6="#999999", unit_Insert="#c8a040", m3506_stator="#8c9197", m3506_rotor="#26262b",
           m3506_AS5048A="#1a6b3c", m3506_shaft="#bbbbbb", m3506_magnet="#c03030", wheel_tpu="#2f2f34", rod_end="#c8c8c8", rod_M3="#b0b0b0",
           bolt="#888888", spacer="#e0a020", rocker_hub="#e0a020", spring_F7556="#555555", spring_arm="#e0a020", spring_stop="#777777",
           hip_encoder_cap="#5b7d84", AS5048A_hip="#1a6b3c", act_="#5b8fd1")
def color(nm):
    for k, v in COL.items():
        if nm.startswith(k): return v
    return "#999999"

parts = []
for link, nm, mat, g in D["report"]:
    mesh = trimesh.load(f"{OUT}/parts_stl/{nm}.stl")
    bid = m.body(link).id
    v = mesh.vertices @ d.xmat[bid].reshape(3, 3).T + d.xpos[bid] * 1000
    parts.append((nm, v, mesh.faces))
zmin = min(v[:, 2].min() for nm, v, f in parts if nm.startswith("wheel_tpu"))
parts = [(nm, v - np.array([0, 0, zmin]), f) for nm, v, f in parts]          # 接地点を z=0 に
allv = np.concatenate([v for _, v, _ in parts])
lo, hi = allv.min(0), allv.max(0)
ctr = (lo + hi) / 2

# ---- 2. 描画用のシーン (部品ごとにメッシュ, 当たり判定なし) ----
spec = mujoco.MjSpec()
spec.visual.global_.offwidth = 2400; spec.visual.global_.offheight = 2400
spec.visual.headlight.ambient = [0.30] * 3; spec.visual.headlight.diffuse = [0.30] * 3; spec.visual.headlight.specular = [0.0] * 3
spec.visual.quality.offsamples = 8
for i, (nm, v, f) in enumerate(parts):
    mh = spec.add_mesh(name=f"m{i}"); mh.uservert = (v / 1000).flatten().tolist(); mh.userface = f.flatten().tolist()
    mh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    c = color(nm); rgb = [int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)]
    mat = spec.add_material(name=f"c{i}"); mat.rgba = rgb + [1]; mat.specular = 0.05; mat.shininess = 0.1; mat.reflectance = 0
    g = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", material=f"c{i}", contype=0, conaffinity=0, group=0)
lt = spec.worldbody.add_light(); lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
lt.dir = [-0.35, 0.45, -0.82]; lt.diffuse = [0.32] * 3; lt.specular = [0] * 3; lt.castshadow = False
lt2 = spec.worldbody.add_light(); lt2.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
lt2.dir = [0.6, -0.3, -0.4]; lt2.diffuse = [0.12] * 3; lt2.specular = [0] * 3; lt2.castshadow = False

def add_cam(name, ex, ey, extent):
    ex = np.asarray(ex, float); ey = np.asarray(ey, float); ez = np.cross(ex, ey)
    R = np.stack([ex, ey, ez], 1); qq = np.zeros(4); mujoco.mju_mat2Quat(qq, R.flatten())
    cam = spec.worldbody.add_camera(name=name)
    cam.pos = (ctr / 1000 + ez * 1.0).tolist(); cam.quat = qq.tolist()
    cam.proj = mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC; cam.fovy = extent / 1000
    return ex, ey

EXT = 1.08 * max(hi - lo)                     # 正面図, 平面図, 側面図は同じ縮尺 (写る範囲, mm)
iso_dir = np.array([1, -1, 1]) / np.sqrt(3)                      # 右前上から見る等角図 (カメラのある方向)
iso_ex = np.cross([0, 0, 1], iso_dir); iso_ex /= np.linalg.norm(iso_ex)
iso_ey = np.cross(iso_dir, iso_ex)
_pv = np.stack([(allv - ctr) @ iso_ex, (allv - ctr) @ iso_ey], 1)
EXT_ISO = 1.06 * 2 * np.abs(_pv).max()
VIEWS = dict(
    front=add_cam("front", [0, 1, 0], [0, 0, 1], EXT),          # 前 (+x) から見る: 右が +y (ロボットの左)
    top=add_cam("top", [0, 1, 0], [-1, 0, 0], EXT),             # 上から見る: 下が前 (+x), 正面図の上に並べる (第三角法)
    side=add_cam("side", [1, 0, 0], [0, 0, 1], EXT),            # ロボットの右 (-y) から見る: 右が前, 正面図の左に並べる (第三角法)
    iso=add_cam("iso", iso_ex, iso_ey, EXT_ISO),
)
EXTS = dict(front=EXT, top=EXT, side=EXT, iso=EXT_ISO)
model = spec.compile(); data = mujoco.MjData(model); mujoco.mj_forward(model, data)

SZ = 2400
def render(name):
    r = mujoco.Renderer(model, SZ, SZ)
    r.update_scene(data, camera=name); rgb = r.render().astype(float)
    r.enable_depth_rendering(); r.update_scene(data, camera=name); dep = r.render().copy(); r.disable_depth_rendering()
    r.enable_segmentation_rendering(); r.update_scene(data, camera=name); seg = r.render()[..., 0].copy(); r.disable_segmentation_rendering()
    r.close()
    bg = seg < 0
    rgb[bg] = 255
    # 輪郭線: 部品の境目 + 奥行きの段差 (同じ部品の重なり)
    edge = np.zeros_like(bg)
    for ax_ in (0, 1):
        ds = np.diff(seg, axis=ax_) != 0
        dd = np.abs(np.diff(dep, axis=ax_)) > 0.004
        e = ds | (dd & ~(np.take(bg, range(1, bg.shape[ax_]), axis=ax_) & np.take(bg, range(bg.shape[ax_] - 1), axis=ax_)))
        if ax_ == 0: edge[1:] |= e; edge[:-1] |= e
        else: edge[:, 1:] |= e; edge[:, :-1] |= e
    rgb[edge] = rgb[edge] * 0.25 + 40 * 0.75
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((SZ // 2, SZ // 2), Image.LANCZOS)
    return np.asarray(im)

def to_img(p, view):
    """世界座標 (mm) -> 画像上の (横, 縦) mm (中心が 0, 縦は上が +)"""
    ex, ey = VIEWS[view]
    return np.array([(np.asarray(p) - ctr) @ ex, (np.asarray(p) - ctr) @ ey])

def dim(ax, p0, p1, off, text, horiz=True, fs=11):
    """寸法線: p0, p1 は画像座標 (mm), off は寸法線までのずらし量"""
    k = dict(color="#1f4e8c", lw=0.9)
    if horiz:
        y = off; ax.plot([p0[0], p0[0]], [p0[1], y], **k, ls=(0, (2, 2))); ax.plot([p1[0], p1[0]], [p1[1], y], **k, ls=(0, (2, 2)))
        ax.annotate("", (p0[0], y), (p1[0], y), arrowprops=dict(arrowstyle="<->", color="#1f4e8c", lw=0.9, shrinkA=0, shrinkB=0))
        ax.text((p0[0] + p1[0]) / 2, y + 3, text, ha="center", va="bottom", color="#1f4e8c", fontsize=fs)
    else:
        x = off; ax.plot([p0[0], x], [p0[1], p0[1]], **k, ls=(0, (2, 2))); ax.plot([p1[0], x], [p1[1], p1[1]], **k, ls=(0, (2, 2)))
        ax.annotate("", (x, p0[1]), (x, p1[1]), arrowprops=dict(arrowstyle="<->", color="#1f4e8c", lw=0.9, shrinkA=0, shrinkB=0))
        ax.text(x - 3, (p0[1] + p1[1]) / 2, text, ha="right", va="center", rotation=90, color="#1f4e8c", fontsize=fs)

# 寸法に使う値
def bb(prefix):
    v = np.concatenate([v for nm, v, _ in parts if nm.startswith(prefix)]); return v.min(0), v.max(0)
box_lo, box_hi = bb("body_")
wR_lo, wR_hi = np.concatenate([v for nm, v, _ in parts if nm.startswith("wheel_tpu") and nm.endswith("_R")]).min(0), np.concatenate([v for nm, v, _ in parts if nm.startswith("wheel_tpu") and nm.endswith("_R")]).max(0)
wL_lo, wL_hi = np.concatenate([v for nm, v, _ in parts if nm.startswith("wheel_tpu") and nm.endswith("_L")]).min(0), np.concatenate([v for nm, v, _ in parts if nm.startswith("wheel_tpu") and nm.endswith("_L")]).max(0)
track = (wL_lo[1] + wL_hi[1]) / 2 - (wR_lo[1] + wR_hi[1]) / 2
wheel_x = (wR_lo[0] + wR_hi[0]) / 2
L_, W_, H_ = hi - lo

TITLE = dict(front="正面図 (前から)", top="平面図 (上から, 下が前)", side="側面図 (ロボットの右側から, 右が前)", iso="斜めから見た図 (右前上からの等角図)")

def annotate(ax, view):
    g = "#555555"
    if view in ("front", "side"):
        ax.axhline(to_img([0, 0, 0], view)[1], color=g, lw=1.0)                      # 床
    if view == "front":
        a, b = to_img([0, lo[1], lo[2]], view), to_img([0, hi[1], lo[2]], view)
        dim(ax, a, b, a[1] - 22, f"全幅 {W_:.0f}")
        a, b = to_img([0, (wR_lo[1] + wR_hi[1]) / 2, 0], view), to_img([0, (wL_lo[1] + wL_hi[1]) / 2, 0], view)
        dim(ax, a, b, a[1] - 9, f"トレッド {track:.0f}", fs=10)
        a, b = to_img([0, lo[1], lo[2]], view), to_img([0, lo[1], hi[2]], view)
        dim(ax, a, b, a[0] - 14, f"全高 {H_:.0f}", horiz=False)
        a, b = to_img([0, hi[1], 0], view), to_img([0, hi[1], box_lo[2]], view)
        dim(ax, (a[0] - 0, a[1]), (b[0], b[1]), a[0] + 18, f"箱の下 {box_lo[2]:.0f}", horiz=False, fs=10)
    if view == "side":
        a, b = to_img([lo[0], 0, lo[2]], view), to_img([hi[0], 0, lo[2]], view)
        dim(ax, a, b, a[1] - 22, f"全長 {L_:.0f}")
        a, b = to_img([box_lo[0], 0, box_hi[2]], view), to_img([box_hi[0], 0, box_hi[2]], view)
        dim(ax, a, b, b[1] + 12, f"箱 {box_hi[0] - box_lo[0]:.0f}", fs=10)
        a, b = to_img([lo[0], 0, 0], view), to_img([lo[0], 0, hi[2]], view)
        dim(ax, a, b, a[0] - 14, f"全高 {H_:.0f}", horiz=False)
        c = to_img([wheel_x, 0, 0], view)
        ax.plot([c[0]], [c[1]], marker="^", color="#1f4e8c", ms=7, clip_on=False)
        ax.text(c[0], c[1] - 5, "接地点", ha="center", va="top", color="#1f4e8c", fontsize=10)
    if view == "top":
        a, b = to_img([lo[0], lo[1], 0], view), to_img([lo[0], hi[1], 0], view)    # lo[0] (後ろ) は画像の上
        dim(ax, a, b, a[1] + 14, f"全幅 {W_:.0f}")
        a, b = to_img([lo[0], hi[1], 0], view), to_img([hi[0], hi[1], 0], view)
        dim(ax, a, b, a[0] + 16, f"全長 {L_:.0f}", horiz=False)
        f_ = to_img([hi[0], 0, 0], view)
        ax.annotate("前", (f_[0], f_[1] - 4), (f_[0], f_[1] - 16), ha="center", va="top", color="#1f4e8c", fontsize=11,
                    arrowprops=dict(arrowstyle="<-", color="#1f4e8c", lw=1.0))

imgs = {}
for v in VIEWS: imgs[v] = render(v)

def panel(ax, view, title=True):
    h = EXTS[view] / 2; mg = 0 if view == "iso" else 28
    ax.imshow(imgs[view], extent=(-h, h, -h, h), interpolation="lanczos")
    annotate(ax, view)
    ax.set_xlim(-h - mg, h + mg); ax.set_ylim(-h - mg, h + mg); ax.set_aspect("equal"); ax.axis("off")
    if title: ax.set_title(TITLE[view], fontsize=14)

def crop(path, margin=24):
    from PIL import ImageChops
    im = Image.open(path).convert("RGB"); bg = Image.new("RGB", im.size, (255, 255, 255))
    b = ImageChops.difference(im, bg).getbbox()
    im.crop((max(b[0] - margin, 0), max(b[1] - margin, 0), min(b[2] + margin, im.width), min(b[3] + margin, im.height))).save(path)

sub = f"  [{LABEL}]" if LABEL else ""
for v in VIEWS:
    fig, ax = plt.subplots(figsize=(9, 9)); panel(ax, v)
    ax.text(0.5, -0.01, f"Twin-Wheeled Robot {VERSION}{sub}  立ち姿勢 (クランク -45deg)  寸法 mm", transform=ax.transAxes,
            ha="center", va="top", fontsize=10, color="#555")
    fig.savefig(f"{VDIR}/{v}.png", dpi=150, bbox_inches="tight", pad_inches=0.25); plt.close(fig)
# 第三角法の配置: 左上 等角図, 右上 平面図, 左下 側面図 (右側から), 右下 正面図
fig = plt.figure(figsize=(16, 16))
for k, v in enumerate(["iso", "top", "side", "front"]):
    ax = fig.add_subplot(2, 2, k + 1); panel(ax, v)
fig.suptitle(f"Twin-Wheeled Robot {VERSION}{sub}  三面図 + 等角図 (第三角法, 同じ縮尺, 寸法 mm)", fontsize=16)
plt.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{VDIR}/sheet_third_angle.png", dpi=110); plt.close(fig); crop(f"{VDIR}/sheet_third_angle.png")
json.dump(dict(length=float(L_), width=float(W_), height=float(H_), track=float(track), box_bottom=float(box_lo[2]),
               box=[float(x) for x in (box_hi - box_lo)]), open(f"{VDIR}/overall_dims.json", "w"), indent=1)
print("views ok", dict(L=round(L_, 1), W=round(W_, 1), H=round(H_, 1), track=round(track, 1), box_bottom=round(box_lo[2], 1)))
