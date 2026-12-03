"""MuJoCo の検証ビデオ (v0.7)。部品ごとの色で描き, 1 場面 1 ファイルの mp4 にしてから連結する。

場面
  1 stand   立位バランス: 4 度傾けた所から立ち直る
  2 push    外乱: 横から 0.1 秒押す (前 1.0, 後ろ 1.0, 前 1.5 N·s)
  3 crouch  屈伸: 立ったまま 屈む -> 伸びる -> 戻る
  4 jump    ジャンプ: 股関節 1.2 N·m (胴体は鉛直方向だけ動ける拘束), 実時間 + 1/4 スロー
制御はどれも validate4.py と同じ簡易 PD (学習した方策ではない)。
車輪は 3506 を 12 V で回す想定で上限 0.12 N·m, 回転速度とともに無負荷 177 rad/s まで直線で下がる。
股関節は 5010 (KV 360 仮定) 4S, 減速 5 で上限 1.2 N·m, 無負荷速度まで直線で下がる。

使い方: MUJOCO_GL=egl python3 -I sim_video.py ../out7_nospring ../videos [場面名 ...]
"""
import os, sys, re, json, subprocess, shutil
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, trimesh
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import palette
from ver import VERSION

OUT = os.path.abspath(sys.argv[1]); VID = os.path.abspath(sys.argv[2]); os.makedirs(VID, exist_ok=True)
ONLY = sys.argv[3:]
W, H, FPS = 1280, 720, 30
FFMPEG = shutil.which("ffmpeg")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONTB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
D = json.load(open(f"{OUT}/model_data.json"))

WHEEL_LIM, WHEEL_W0 = 0.12, 141 * 12 * 2 * np.pi / 60
HIP_LIM, HIP_W0 = 1.2, 360 * 14.8 * 2 * np.pi / 60 / 5

COL = palette.ELEC | dict(body_box="#b8c0c8", body_lid="#d0d6dc", act_shell="#8d96a0", act_motor="#4d555e", crank="#d4572a",
                          rocker="#e0a020", outer_plate="#9aa3ad", post="#9aa3ad", unit_bottom="#44636a", unit_encoder="#5b7d84",
                          unit_C="#333333", unit_phi6="#999999", unit_Insert="#c8a040", m3506_stator="#8c9197", m3506_rotor="#26262b",
                          m3506_AS5048A="#1a6b3c", m3506_shaft="#bbbbbb", m3506_magnet="#c03030", wheel_tpu="#2f2f34",
                          rod_end="#c8c8c8", rod_M3="#b0b0b0", bolt="#888888", spacer="#e0a020", rocker_hub="#e0a020",
                          spring_F7556="#555555", spring_arm="#e0a020", spring_stop="#777777", hip_encoder_cap="#5b7d84",
                          AS5048A_hip="#1a6b3c", act_="#5b8fd1")


def color(nm):
    for k, v in COL.items():
        if nm.startswith(k): return [int(v[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [0.6, 0.6, 0.6]


def build_model(slide_z=False):
    """シミュレーション用の twin_wheeled_navigater.xml に, 見た目だけの部品メッシュ (色つき) を足す。元の 1 リンク 1 メッシュは隠す"""
    xml = open(f"{OUT}/twin_wheeled_navigater.xml").read().replace('meshdir="meshes"', f'meshdir="{OUT}/meshes"')
    if slide_z:
        xml = xml.replace('<freejoint name="root"/>', '<joint name="root_z" type="slide" axis="0 0 1"/>')
    for s in "RL":   # 股関節と車輪のトルク上限は制御側で決めるので, ここでは広げておく
        xml = re.sub(rf'(<motor name="hip_{s}" joint="hip_{s}") ctrlrange="[^"]*"', r'\1 ctrlrange="-5 5"', xml)
        xml = re.sub(rf'(<motor name="wheel_{s}" joint="wheel_{s}") ctrlrange="[^"]*"', r'\1 ctrlrange="-1 1"', xml)
    spec = mujoco.MjSpec.from_string(xml)
    spec.visual.global_.offwidth = W; spec.visual.global_.offheight = H
    spec.visual.quality.offsamples = 8; spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.45] * 3; spec.visual.headlight.diffuse = [0.18] * 3; spec.visual.headlight.specular = [0] * 3
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH: g.group = 1                    # 元のリンクのメッシュ (隠す)
        if g.name == "floor": g.group = 2
    tex = spec.add_texture(name="floor2", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.90, 0.90, 0.89], rgb2=[0.80, 0.81, 0.82], width=512, height=512)
    mat = spec.add_material(name="floor2"); mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor2"
    mat.texrepeat = [30, 30]; mat.reflectance = 0.0; mat.specular = 0.0; mat.shininess = 0.0
    for g in spec.geoms:
        if g.name == "floor": g.material = "floor2"
    for i, (link, nm, matk, g) in enumerate(D["report"]):
        mesh = trimesh.load(f"{OUT}/parts_stl/{nm}.stl")
        if len(mesh.faces) > 60000: mesh = mesh.simplify_quadric_decimation(face_count=60000)
        mh = spec.add_mesh(name=f"vis{i}"); mh.uservert = (mesh.vertices / 1000).flatten().tolist(); mh.userface = mesh.faces.flatten().tolist()
        mh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        mt = spec.add_material(name=f"visc{i}"); mt.rgba = color(nm) + [1]; mt.specular = 0.15; mt.shininess = 0.3
        body = spec.body(link)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"vis{i}", material=f"visc{i}", contype=0, conaffinity=0, group=2,
                      mass=0, density=0)
    for l in spec.lights:                                                       # twin_wheeled_navigater.xml の真上の照明は影を落とさない
        l.castshadow = False; l.diffuse = [0.25] * 3; l.specular = [0] * 3
    # 影はスポットライトで落とす (平行光源だと遠くの床に影のにじみが出た)。カメラに合わせて動かす (mode=trackcom)
    lt = spec.body("base").add_light(); lt.type = mujoco.mjtLightType.mjLIGHT_SPOT
    lt.pos = [0.45, -0.55, 1.6]; d_ = np.array([-0.45, 0.55, -1.6]); lt.dir = (d_ / np.linalg.norm(d_)).tolist()
    lt.cutoff = 50; lt.exponent = 2; lt.diffuse = [0.5] * 3; lt.specular = [0.05] * 3; lt.castshadow = True
    lt.mode = mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM
    sky = spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                           rgb1=[0.86, 0.90, 0.95], rgb2=[0.98, 0.98, 0.99], width=512, height=3072)
    m = spec.compile()
    return m


def pitch(q):
    w, x, y, z = q
    return np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))


class Ctl:
    """validate4.py と同じ簡易 PD + モータの速度による上限"""
    def __init__(self, m):
        self.m = m
        self.jh = [m.joint(f"hip_{s}") for s in "RL"]; self.jw = [m.joint(f"wheel_{s}") for s in "RL"]
        self.hip_tau = np.zeros(2); self.wheel_tau = np.zeros(2)

    def hips(self, d, tgt, lim=HIP_LIM):
        for k, j in enumerate(self.jh):
            w = d.qvel[j.dofadr[0]]
            tmax = lim * max(0.0, 1 - abs(w) / HIP_W0)
            d.ctrl[k] = self.hip_tau[k] = np.clip(30 * (tgt - d.qpos[j.qposadr[0]]) - 0.8 * w, -tmax, tmax)

    th0 = 0.0      # 釣り合う傾き (重心が車輪より後ろにあるぶん前に傾いて釣り合う)。trim() で求める

    def wheels(self, d, x_ref=0.0):
        th = pitch(d.qpos[3:7]); u = 2.0 * (th - self.th0) + 0.12 * d.qvel[4] + 0.6 * (d.qpos[0] - x_ref) + 0.5 * d.qvel[0]
        for k, j in enumerate(self.jw):
            w = d.qvel[j.dofadr[0]]
            tmax = WHEEL_LIM * max(0.0, 1 - abs(w) / WHEEL_W0)
            d.ctrl[2 + k] = self.wheel_tau[k] = np.clip(u, -tmax, tmax)
        return th


class Writer:
    """1 場面 = 1 ファイル。ffmpeg に生のフレームを流し, 終わったら名前を付け替える"""
    def __init__(self, path):
        self.path = path; self.tmp = path[:-4] + ".part.mp4"
        self.p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.tmp], stdin=subprocess.PIPE)
        self.n = 0

    def add(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes()); self.n += 1

    def close(self):
        self.p.stdin.close(); rc = self.p.wait()
        if rc != 0: raise RuntimeError(f"ffmpeg failed {self.path}")
        os.replace(self.tmp, self.path)
        print(f"  {os.path.basename(self.path)}: {self.n} frames ({self.n / FPS:.1f} s)")


F_T = ImageFont.truetype(FONTB, 34); F_S = ImageFont.truetype(FONT, 22); F_V = ImageFont.truetype(FONT, 24); F_N = ImageFont.truetype(FONT, 18)


def overlay(img, title, sub, vals, t, speed=None, note=None):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, 0, W, 92], fill=(255, 255, 255, 200))
    dr.text((28, 10), title, font=F_T, fill=(30, 30, 30))
    dr.text((30, 54), sub, font=F_S, fill=(70, 70, 70))
    tt = f"t = {t:5.2f} s" + (f"   ({speed})" if speed else "")
    dr.text((W - 28 - dr.textlength(tt, font=F_V), 14), tt, font=F_V, fill=(30, 30, 30))
    if vals:
        h = 16 + 34 * len(vals)
        dr.rectangle([20, H - 20 - h, 470, H - 20], fill=(255, 255, 255, 205))
        for i, (k, v) in enumerate(vals):
            dr.text((36, H - 20 - h + 10 + 34 * i), k, font=F_V, fill=(60, 60, 60))
            dr.text((300, H - 20 - h + 10 + 34 * i), v, font=F_V, fill=(20, 20, 20))
    foot = f"Twin-Wheeled Robot {VERSION} / MuJoCo / 簡易 PD 制御 (学習した方策ではない)" + (f" / {note}" if note else "")
    dr.text((W - 28 - dr.textlength(foot, font=F_N), H - 34), foot, font=F_N, fill=(90, 90, 90))
    return np.asarray(im)


def card(title, lines):
    im = Image.new("RGB", (W, H), (246, 247, 248)); dr = ImageDraw.Draw(im)
    dr.text((90, 230), title, font=ImageFont.truetype(FONTB, 52), fill=(30, 30, 30))
    for i, s in enumerate(lines):
        dr.text((94, 320 + 44 * i), s, font=ImageFont.truetype(FONT, 28), fill=(70, 70, 70))
    return np.asarray(im)


def hold(wr, img, sec):
    for _ in range(int(sec * FPS)): wr.add(img)


def arrow(scn, p0, p1, rgba=(0.85, 0.1, 0.1, 1), width=0.012):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(p0, float), np.asarray(p1, float))
    scn.ngeom += 1


def make_cam(az=125.0, el=-14.0, dist=0.72):
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = az; cam.elevation = el; cam.distance = dist
    return cam


def scene_opt():
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[2] = 1
    return opt


def run_free(name, title, sub, hip_tgt, push=None, T=8.0, pitch0=0.0, cam_az=125.0, note=None):
    """胴体が自由に動くモデル。hip_tgt(t) は股関節の目標 (+ が屈む), push = [(t0, 力積 N·s), ...] は前向きを + で 0.1 s 押す"""
    m = build_model(); d = mujoco.MjData(m); c = Ctl(m)
    # 釣り合いの傾きを先に求める (同じ PD で 4 秒立たせて, 最後の傾きを使う)
    mujoco.mj_resetData(m, d)
    for _ in range(int(4.0 / m.opt.timestep)):
        c.hips(d, 0.0); c.wheels(d); mujoco.mj_step(m, d)
    Ctl.th0 = pitch(d.qpos[3:7])
    mujoco.mj_resetData(m, d)
    if pitch0:
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([0, 1.0, 0]), Ctl.th0 + np.radians(pitch0)); d.qpos[3:7] = q
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W); cam = make_cam(az=cam_az); opt = scene_opt()
    base = m.body("base").id
    look = d.xpos[base].copy()
    wr = Writer(f"{VID}/{name}.mp4")
    steps_per_frame = int(round(1 / FPS / m.opt.timestep))
    maxp, maxw, maxh = 0.0, 0.0, 0.0
    n = int(T * FPS)
    for fi in range(n):
        f_now = 0.0
        for _ in range(steps_per_frame):
            c.hips(d, hip_tgt(d.time)); th = c.wheels(d)
            f = 0.0
            for (t0, J) in (push or []):
                if t0 <= d.time < t0 + 0.1: f = J / 0.1
            d.xfrc_applied[base, 0] = f; f_now = f if f else f_now
            mujoco.mj_step(m, d)
            if d.time > 0.5: maxp = max(maxp, abs(th - Ctl.th0))
            maxw = max(maxw, np.abs(c.wheel_tau).max()); maxh = max(maxh, np.abs(c.hip_tau).max())
        look = 0.85 * look + 0.15 * d.xpos[base]
        cam.lookat[:] = [look[0], look[1], 0.12]
        r.update_scene(d, cam, opt)
        if f_now:
            p = d.xpos[base] + np.array([0, 0, 0.02])
            s = np.sign(f_now)
            arrow(r.scene, p - s * np.array([0.30, 0, 0]), p - s * np.array([0.13, 0, 0]))
        img = r.render()
        th = pitch(d.qpos[3:7])
        vals = [("胴体のピッチ", f"{np.degrees(th):+5.1f} deg (釣り合い {np.degrees(Ctl.th0):+.1f})"),
                ("車輪トルク (右, 左)", f"{c.wheel_tau[0]:+.3f}, {c.wheel_tau[1]:+.3f} N·m"),
                ("股関節トルク (右, 左)", f"{c.hip_tau[0]:+.2f}, {c.hip_tau[1]:+.2f} N·m"),
                ("胴体の高さ / 前後位置", f"{d.qpos[2] * 1000:5.0f} / {d.qpos[0] * 1000:+5.0f} mm")]
        if push:
            done = [J for (t0, J) in push if d.time >= t0]
            vals.append(("押した力積", "  ".join(f"{J:+.1f}" for J in done) + (" N·s" if done else "-")))
        wr.add(overlay(img, title, sub, vals, d.time, note=note))
    wr.close(); r.close()
    fell = abs(pitch(d.qpos[3:7])) > np.radians(45)
    res = dict(trim_pitch_deg=round(float(np.degrees(Ctl.th0)), 1), max_pitch_deg=round(float(np.degrees(maxp)), 1), max_wheel_tau=round(float(maxw), 3), max_hip_tau=round(float(maxh), 2), fell=bool(fell))
    print(f"  {name}: {res}")
    return res


def run_jump(name="04_jump"):
    m = build_model(slide_z=True); d = mujoco.MjData(m); c = Ctl(m)
    mujoco.mj_forward(m, d)
    jz = m.joint("root_z"); wid = [m.body(f"wheel_{s}").id for s in "RL"]; R_W = 0.040
    Q_CROUCH, Q_END, TAU = 0.65, -0.43, 1.2
    # 立ち姿勢の高さ
    for _ in range(int(2.5 / m.opt.timestep)):
        c.hips(d, 0.0); d.ctrl[2:4] = 0; mujoco.mj_step(m, d)
    z_stand = d.qpos[jz.qposadr[0]]
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W); cam = make_cam(az=90.0, el=-6.0, dist=0.66); opt = scene_opt()
    cam.lookat[:] = [d.xpos[m.body("base").id][0] - 0.02, 0.0, 0.15]
    frames = []           # (img を作るための状態) は重いので, 120 fps で描いて実時間とスローに使い分ける
    FS = 120; spf = int(round(1 / FS / m.opt.timestep))
    phase, t_push, clr, zmax, t_lift, t_land = "settle", 1.8, 0.0, 0.0, None, None
    T_END = 3.3
    hist = []
    while d.time < T_END:
        for _ in range(spf):
            if d.time < 1.0: c.hips(d, Q_CROUCH * d.time / 1.0)
            elif d.time < t_push: c.hips(d, Q_CROUCH)
            elif phase in ("settle", "push"):
                phase = "push"
                for k, j in enumerate(c.jh):
                    w = d.qvel[j.dofadr[0]]
                    d.ctrl[k] = c.hip_tau[k] = -TAU * max(0.0, 1 - abs(w) / HIP_W0)
                if min(d.qpos[j.qposadr[0]] for j in c.jh) <= Q_END: phase = "hold"
            else:
                tgt = Q_END if d.time < 2.7 else Q_END + (0.0 - Q_END) * min(1.0, (d.time - 2.7) / 0.5)
                c.hips(d, tgt, lim=TAU)
            d.ctrl[2:4] = 0; c.wheel_tau[:] = 0
            mujoco.mj_step(m, d)
            wz = min(d.xpos[b][2] for b in wid) - R_W
            if wz > 0.002 and t_lift is None and d.time > t_push: t_lift = d.time
            if t_lift and t_land is None and wz <= 0.0005 and d.time > t_lift + 0.02: t_land = d.time
            clr = max(clr, wz); zmax = max(zmax, d.qpos[jz.qposadr[0]])
        r.update_scene(d, cam, opt)
        img = r.render().copy()
        wz = max(0.0, min(d.xpos[b][2] for b in wid) - R_W)
        hist.append((d.time, img, phase, c.hip_tau.copy(), wz, d.qpos[jz.qposadr[0]] - z_stand))
    r.close()
    title = "ジャンプ: 股関節 1.2 N·m"
    sub = "屈んでから 1.2 N·m で脚を伸ばす。胴体は上下だけ動ける拘束。速度によるトルク低下は悲観側"
    def label(t, ph, wz):
        if ph == "settle": return "屈む"
        if ph == "push": return "蹴る (1.2 N·m)"
        if wz > 0.0005 or (t_land and t < t_land): return "空中"
        return "着地して立ち姿勢へ戻す"
    def frame(h, speed):
        t, img, ph, tau, wz, dz = h
        vals = [("局面", label(t, ph, wz)), ("股関節トルク (右, 左)", f"{tau[0]:+.2f}, {tau[1]:+.2f} N·m"),
                ("車輪と床のすきま", f"{wz * 100:4.1f} cm"), ("胴体 (立ち姿勢から)", f"{dz * 100:+5.1f} cm")]
        return overlay(img, title, sub, vals, t, speed=speed, note="KV 360 を仮定")
    wr = Writer(f"{VID}/{name}.mp4")
    for h in hist[::FS // FPS]: wr.add(frame(h, "実時間"))
    sl = [h for h in hist if t_push - 0.1 <= h[0] <= (t_land or t_push + 0.5) + 0.25]
    for h in sl[::1]: wr.add(frame(h, "1/4 スロー"))
    for _ in range(FPS): wr.add(frame(sl[-1], "1/4 スロー"))
    wr.close()
    res = dict(clearance_cm=round(clr * 100, 1), body_rise_cm=round((zmax - z_stand) * 100, 1),
               push_s=round((t_lift - t_push), 3) if t_lift else None, flight_s=round(t_land - t_lift, 3) if (t_land and t_lift) else None)
    print(f"  {name}: {res}")
    return res


if __name__ == "__main__":
    results = {}
    scenes = ["stand", "push", "crouch", "jump"]
    if ONLY: scenes = [s for s in scenes if s in ONLY]
    if "stand" in scenes:
        results["01_stand"] = run_free("01_stand", "立位バランス", "釣り合いの傾きからさらに前へ 4 度傾けて放す。車輪だけで立ち直り, 元の位置へ戻る",
                                       lambda t: 0.0, T=6.0, pitch0=4.0)
    if "push" in scenes:
        results["02_push"] = run_free("02_push", "外乱: 前後に押す", "胴体の中心を前後方向に 0.1 秒押す (前 1.0, 後ろ 1.0, 前 1.5 N·s)。車輪トルクの上限 0.12 N·m",
                                      lambda t: 0.0, push=[(1.5, 1.0), (4.0, -1.0), (6.5, 1.5)], T=9.5)
    if "crouch" in scenes:
        def tgt(t):
            key = [(0, 0), (1.0, 0), (2.5, 0.6), (3.5, 0.6), (5.0, -0.35), (6.0, -0.35), (7.0, 0.0), (9, 0.0)]
            ts, qs = zip(*key); return float(np.interp(t, ts, qs))
        results["03_crouch"] = run_free("03_crouch", "屈伸しながら立つ", "股関節の目標: 立ち -> 屈む (+0.6 rad) -> 伸びる (-0.35 rad) -> 立ち",
                                        tgt, T=8.5)
    if "jump" in scenes:
        results["04_jump"] = run_jump()
    json.dump(results, open(f"{VID}/results_{'_'.join(scenes)}.json", "w"), ensure_ascii=False, indent=1, default=float)
    names = ["01_stand", "02_push", "03_crouch", "04_jump"]
    if all(os.path.exists(f"{VID}/{n}.mp4") for n in names):
        wr = Writer(f"{VID}/00_title.mp4")
        hold(wr, card(f"Twin-Wheeled Robot {VERSION}  MuJoCo の検証", [
            "1. 立位バランス   2. 前後に押す   3. 屈伸   4. ジャンプ (股関節 1.2 N·m)",
            "制御はどれも簡易 PD (学習した方策ではない)。車輪は 3506 を 12 V, 上限 0.12 N·m",
            "股関節は 5010 (KV 360 を仮定) 4S, 減速 5, 上限 1.2 N·m。どちらも速度でトルクが下がる"]), 3.0)
        wr.close()
        lst = f"{VID}/concat.txt"
        open(lst, "w").write("".join(f"file '{VID}/{n}.mp4'\n" for n in ["00_title"] + names))
        tmp = f"{VID}/TWR_{VERSION}_mujoco_all.part.mp4"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", tmp], check=True)
        os.replace(tmp, f"{VID}/TWR_{VERSION}_mujoco_all.mp4"); os.remove(lst)
        print("  all:", f"TWR_{VERSION}_mujoco_all.mp4")
