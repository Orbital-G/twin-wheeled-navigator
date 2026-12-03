"""MuJoCo (EGL) で部品メッシュを正投影 + 輪郭線つきで描く小さな道具"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from PIL import Image

def cam_axes(view_dir, up=(0, 0, 1)):
    """カメラのある方向 view_dir (中心から見て) と上方向から画像の右 ex, 上 ey を求める"""
    vd = np.asarray(view_dir, float); vd /= np.linalg.norm(vd)
    ex = np.cross(up, vd)
    if np.linalg.norm(ex) < 1e-6: ex = np.cross([0, 1, 0], vd)
    ex /= np.linalg.norm(ex); ey = np.cross(vd, ex)
    return ex, ey

def render(items, cams, size=1600, light_dir=(-0.35, 0.45, -0.82)):
    """items: [(verts_mm, faces, '#rrggbb')], cams: {name: (ex, ey, extent_mm, center_mm)} -> {name: RGB 配列 (size/2)}"""
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth = size; spec.visual.global_.offheight = size
    spec.visual.headlight.ambient = [0.30] * 3; spec.visual.headlight.diffuse = [0.30] * 3; spec.visual.headlight.specular = [0] * 3
    spec.visual.quality.offsamples = 8
    for i, (v, f, c) in enumerate(items):
        mh = spec.add_mesh(name=f"m{i}"); mh.uservert = (np.asarray(v) / 1000).flatten().tolist(); mh.userface = np.asarray(f).flatten().tolist()
        mh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        rgb = [int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        mat = spec.add_material(name=f"c{i}"); mat.rgba = rgb + [1]; mat.specular = 0.05; mat.shininess = 0.1
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", material=f"c{i}", contype=0, conaffinity=0)
    for d_, df in ((light_dir, 0.32), ((0.6, -0.3, -0.4), 0.12)):
        lt = spec.worldbody.add_light(); lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        lt.dir = list(d_); lt.diffuse = [df] * 3; lt.specular = [0] * 3; lt.castshadow = False
    for name, (ex, ey, ext, ctr) in cams.items():
        ex = np.asarray(ex, float); ey = np.asarray(ey, float); ez = np.cross(ex, ey)
        qq = np.zeros(4); mujoco.mju_mat2Quat(qq, np.stack([ex, ey, ez], 1).flatten())
        cam = spec.worldbody.add_camera(name=name); cam.pos = (np.asarray(ctr) / 1000 + ez * 1.0).tolist(); cam.quat = qq.tolist()
        cam.proj = mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC; cam.fovy = ext / 1000
    model = spec.compile(); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    out = {}
    r = mujoco.Renderer(model, size, size)
    for name in cams:
        r.update_scene(data, camera=name); rgb = r.render().astype(float)
        r.enable_depth_rendering(); r.update_scene(data, camera=name); dep = r.render().copy(); r.disable_depth_rendering()
        r.enable_segmentation_rendering(); r.update_scene(data, camera=name); seg = r.render()[..., 0].copy(); r.disable_segmentation_rendering()
        bg = seg < 0; rgb[bg] = 255
        edge = np.zeros_like(bg)
        for a in (0, 1):
            e = (np.diff(seg, axis=a) != 0) | (np.abs(np.diff(dep, axis=a)) > 0.0015)
            if a == 0: edge[1:] |= e; edge[:-1] |= e
            else: edge[:, 1:] |= e; edge[:, :-1] |= e
        rgb[edge] = rgb[edge] * 0.25 + 40 * 0.75
        out[name] = np.asarray(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((size // 2, size // 2), Image.LANCZOS))
    r.close()
    return out
