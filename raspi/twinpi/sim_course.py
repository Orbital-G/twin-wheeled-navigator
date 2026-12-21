"""シミュレーション (Mac) のコース: ハードル 2 本 → 坂の山 → 床の角材 と AprilTag を MuJoCo のモデルに足し,
顔のカメラの画像を描いて Pi と同じタグの検出 (twinpi/tags.py) に渡す。寸法は学習 (learning/twr/cfg.py の HURDLE) の範囲の中。

レーンは +x 向き, 真ん中は y = 0, ロボットは原点から +x を向いて置く。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

COURSE = {
    "first": 1.0, "gap": 1.5, "gap_slope": 1.0, "gap_jump": 1.0,   # m (置いた所 → ハードル 1 → 2 → 坂 → 角材)
    "bar_h": [0.24, 0.23], "bar_width": [0.42, 0.40],             # m (バーの下の端の高さ, 柱の間)
    "hump_height": 0.05, "hump_ramp_deg": 10.0, "hump_top": 0.5,
    "jump_height": 0.03, "jump_depth": 0.04,
    "lane_width": 1.2,
    "tag_size": 0.10,       # m (黒い枠の外の辺)
    "tag_outside": 0.08,    # m (ハードルのタグの中心: 柱の間の端からさらに外へ)
    "tag_side": 0.35,       # m (坂と角材のタグ: レーンの真ん中から横)
    "tag_z": [0.18, 0.15, 0.2, 0.14],
    "tag_ids": [[0, 1], [2, 3], [4], [5]],   # 関門ごとのタグの番号 (左, 右 の順)
}


@dataclass
class CourseInfo:
    gate_x: list            # 関門の位置 (タグの並び) の x
    cross_x: list           # 越えたとみなす x (学習と同じ)
    nav_course: list        # config.yaml の nav.course と同じ形
    hurdle_geoms: set = field(default_factory=set)


def _tag_image(tag_id, px=200):
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = cv2.aruco.generateImageMarker(d, tag_id, px, borderBits=1)
    mg = px // 8
    img = cv2.copyMakeBorder(img, mg, mg, mg, mg, cv2.BORDER_CONSTANT, value=255)   # 白い縁
    return np.repeat(img[:, :, None], 3, 2), (px + 2 * mg) / px


def _add_tag(spec, tag_id, pos, size):
    rgb, scale = _tag_image(tag_id)
    name = f"tag{tag_id}"
    tex = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=rgb.shape[1], height=rgb.shape[0],
                           nchannel=3)
    tex.data = np.flipud(rgb).tobytes()
    mat = spec.add_material(name=name + "_m")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    mat.emission = 0.6
    h = size * scale / 2
    mesh = spec.add_mesh(name=name + "_q")   # y-z 面の四角, 表 (タグの面) は -x 向き
    mesh.uservert = [0, h, -h, 0, -h, -h, 0, -h, h, 0, h, h, 0.003, h, -h, 0.003, -h, -h, 0.003, -h, h, 0.003, h, h]
    mesh.usertexcoord = [0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    mesh.userface = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7]
    mesh.userfacetexcoord = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7]
    b = spec.worldbody.add_body(name=name + "_b", pos=list(pos))
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name + "_q", material=name + "_m", contype=0, conaffinity=0)
    # 板 (タグの裏, 当たらない)
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, h * 1.05, h * 1.05], pos=[0.008, 0, 0],
               rgba=[0.6, 0.6, 0.6, 1], contype=0, conaffinity=0)


# 当たる物。twin.xml の既定 (<default> の geom) は contype 0 (見た目だけ) なので, 足した物にははっきり書く
SOLID = {"contype": 1, "conaffinity": 1, "friction": [1.0, 0.01, 0.001], "condim": 3}


def add_face_camera(spec, cam_pos=(0.109, 0.035, 0.017), cam_fovy=41.0):
    """顔のカメラ ("face"): 胴体の +x を向き, 画像の上が胴体の +z (MuJoCo のカメラは -z を見て +y が上)。"""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64).reshape(-1))
    spec.body("base").add_camera(name="face", pos=list(cam_pos), quat=q, fovy=cam_fovy)


def add_course(spec, c=COURSE, cam_pos=(0.109, 0.035, 0.017), cam_fovy=41.0):
    """spec (twin.xml の MjSpec) にコースと顔のカメラ (胴体の "face") を足す。CourseInfo を返す。"""
    W = c["lane_width"]
    x1 = c["first"]
    x2 = x1 + c["gap"]
    xs = x2 + c["gap_slope"]
    H, th, T = c["hump_height"], math.radians(c["hump_ramp_deg"]), c["hump_top"]
    L = H / math.tan(th)
    xj = xs + 2 * L + T + c["gap_jump"]
    hurdle_names = []
    # ハードル: 柱 2 本とバー (当たる)
    for k, (x, bh, bw) in enumerate(zip([x1, x2], c["bar_h"], c["bar_width"])):
        r = 0.01
        for sgn in (1, -1):
            n = f"hurdle{k}_post{'L' if sgn > 0 else 'R'}"
            spec.worldbody.add_geom(name=n, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, (bh + 0.06) / 2, 0],
                                    pos=[x, sgn * (bw / 2 + r), (bh + 0.06) / 2], rgba=[0.9, 0.5, 0.1, 1], **SOLID)
            hurdle_names.append(n)
        n = f"hurdle{k}_bar"
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array([1.0, 0, 0]), math.pi / 2)
        spec.worldbody.add_geom(name=n, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, bw / 2 + 2 * r, 0],
                                pos=[x, 0, bh + r], quat=q, rgba=[0.9, 0.2, 0.1, 1], **SOLID)
        hurdle_names.append(n)
    # 坂の山 (台形の柱)
    hump = spec.add_mesh(name="hump")
    vs = []
    for y in (-W / 2, W / 2):
        vs += [xs, y, 0, xs + L, y, H, xs + L + T, y, H, xs + 2 * L + T, y, 0]
    hump.uservert = vs
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="hump", rgba=[0.55, 0.6, 0.7, 1], **SOLID)
    # 角材
    jh, jd = c["jump_height"], c["jump_depth"]
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[jd / 2, W / 2, jh / 2],
                            pos=[xj + jd / 2, 0, jh / 2], rgba=[0.7, 0.5, 0.3, 1], **SOLID)
    # タグ
    s = c["tag_size"]
    ids = c["tag_ids"]
    nav = []
    for k, (x, bh, bw) in enumerate(zip([x1, x2], c["bar_h"], c["bar_width"])):
        lat = bw / 2 + c["tag_outside"]
        tags = {}
        for tid, sgn in zip(ids[k], (1, -1)):
            _add_tag(spec, tid, (x, sgn * lat, c["tag_z"][k]), s)
            tags[tid] = sgn * lat
        nav.append({"kind": "hurdle", "height": bh, "cross": 0.05, "tags": tags})
    _add_tag(spec, ids[2][0], (xs, c["tag_side"], c["tag_z"][2]), s)
    nav.append({"kind": "slope", "height": H, "cross": 2 * L + T + 0.05, "tags": {ids[2][0]: c["tag_side"]}})
    _add_tag(spec, ids[3][0], (xj, -c["tag_side"], c["tag_z"][3]), s)
    nav.append({"kind": "jump", "height": jh, "cross": jd + 0.05, "tags": {ids[3][0]: -c["tag_side"]}})
    add_face_camera(spec, cam_pos, cam_fovy)
    return CourseInfo(gate_x=[x1, x2, xs, xj], cross_x=[x1 + 0.05, x2 + 0.05, xs + 2 * L + T + 0.05, xj + jd + 0.05],
                      nav_course=nav, hurdle_geoms=set(hurdle_names))


class SimTagCamera:
    """顔のカメラの画像を fps で描いてタグを探す。見つけた結果は latency_s たってから poll() で渡す (Pi の遅れの真似)。"""

    def __init__(self, world, tag_size, fps=10.0, latency_s=0.06, size=(640, 480)):
        from .tags import TagDetector
        self.world = world
        m = world.m
        m.vis.map.znear = 0.03 / m.stat.extent       # 顔の部品を写さない (カメラから 3 cm より手前は切る)
        self.cam = m.camera("face").id
        w, h = size
        self.renderer = mujoco.Renderer(m, h, w)
        fy = (h / 2) / math.tan(math.radians(float(m.cam_fovy[self.cam])) / 2)
        self.K = np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
        self.det = TagDetector(self.K, np.zeros(5), tag_size)
        self.dt, self.latency = 1.0 / fps, latency_s
        self.t_next = 0.0
        self.pending = []
        self.last_img = None
        self.last_tags = []

    def poll(self):
        w = self.world
        if w.t >= self.t_next:
            self.t_next = w.t + self.dt
            self.renderer.update_scene(w.d, camera=self.cam)
            img = self.renderer.render()
            gray = img.mean(-1).astype(np.uint8)
            tags = self.det(gray)
            self.last_img, self.last_tags = img, tags
            self.pending.append((w.t, tags))
        out = [p for p in self.pending if w.t >= p[0] + self.latency]
        self.pending = [p for p in self.pending if w.t < p[0] + self.latency]
        return out
