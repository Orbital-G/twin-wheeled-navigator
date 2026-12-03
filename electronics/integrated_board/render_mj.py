"""KiCad の STEP から作ったメッシュ (mesh.pkl) を MuJoCo で描く"""
import os, sys, pickle, struct
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
W, H = 1800, 1200
BW, BH = 68.5, 54.76
CX, CY = 100 + BW / 2, -(100 + BH / 2)       # STEP 座標での基板の中心


def write_stl(path, P, T):
    tri = P[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(T)))
        rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"] = n; rec["v"] = tri
        f.write(rec.tobytes())


def model(with_pi, imu_alpha=1.0):
    g = pickle.load(open(os.path.join(OUT, "mesh.pkl"), "rb"))
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth = W; spec.visual.global_.offheight = H
    spec.visual.headlight.ambient = [0.42] * 3; spec.visual.headlight.diffuse = [0.35] * 3; spec.visual.headlight.specular = [0.05] * 3
    spec.visual.quality.shadowsize = 4096
    wb = spec.worldbody
    os.makedirs(os.path.join(OUT, "stl"), exist_ok=True)
    for i, (col, (P, T)) in enumerate(g.items()):
        P = (P - np.array([CX, CY, 0.0])) / 1000.0
        fn = os.path.join(OUT, "stl", f"g{i}.stl"); write_stl(fn, P, T)
        spec.add_mesh(name=f"m{i}", file=fn)
        c = np.array(col)
        if np.allclose(c, (0.08, 0.2, 0.14), atol=0.02):          # 基板はマットな濃い緑
            c = np.array([0.10, 0.26, 0.17])
        mat = spec.add_material(name=f"mat{i}", rgba=list(c) + [1], specular=0.15, shininess=0.3)
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", material=f"mat{i}")
    # 床
    spec.add_material(name="floor", rgba=[0.93, 0.93, 0.92, 1])
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.5, 0.5, 0.01], pos=[0, 0, -0.0025], material="floor")
    u2x = lambda u: (u - BW / 2) / 1000.0
    v2y = lambda v: (v - BH / 2) / 1000.0
    # IMU モジュール (スペーサ 3 mm の上)
    spec.add_material(name="imu", rgba=[0.45, 0.28, 0.62, imu_alpha])
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0127, 0.0089, 0.0008], pos=[u2x(31.7), v2y(25.6), 0.0016 + 0.003 + 0.0008], material="imu")
    for du in (-1, 1):
        for dv in (-1, 1):
            wb.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0022, 0.0015], pos=[u2x(31.7 + du * 10.16), v2y(25.6 + dv * 6.36), 0.0016 + 0.0015], rgba=[0.75, 0.72, 0.6, 1])
    if with_pi:
        z0 = 0.0016 + 0.0085
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0325, 0.015, 0.0007], pos=[u2x(34.25), v2y(27.38), z0 + 0.0007 + 0.0025], rgba=[0.1, 0.45, 0.2, 0.35])
    light = wb.add_light(pos=[0.05, -0.08, 0.25], dir=[-0.2, 0.3, -1.0], diffuse=[0.55] * 3, specular=[0.1] * 3, castshadow=True)
    return spec.compile()


def render(m, name, az, el, dist, lookat=(0, 0, 0.003), ortho=False):
    r = mujoco.Renderer(m, H, W)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera(); cam.azimuth = az; cam.elevation = el; cam.distance = dist; cam.lookat[:] = lookat
    if ortho:
        m.vis.global_.orthographic = 1; m.vis.global_.fovy = 21.24
    else:
        m.vis.global_.orthographic = 0; m.vis.global_.fovy = 30.0
    r.update_scene(d, camera=cam)
    img = r.render()
    Image.fromarray(img).save(os.path.join(OUT, name))
    print("saved", name)


if __name__ == "__main__":
    m = model(False)
    render(m, "pcb3d_iso.png", az=-125, el=-38, dist=0.19)
    render(m, "pcb3d_iso_back.png", az=55, el=-38, dist=0.19)
    render(m, "pcb3d_top.png", az=90, el=-89.99, dist=0.2, ortho=True, lookat=(0.0, -0.0012, 0.003))

