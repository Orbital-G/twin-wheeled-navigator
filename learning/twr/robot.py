"""ロボットモデル (MJCF) の読み込み。

- 物理パラメータはすべて MJCF から読む (モデルは今後も変わるので、学習コードに数値を書き写さない)
- 依存してよいのは関節名・ボディ名・ループ構造だけ。足りなければ check_structure() がすぐ落とす
- Genesis で MJCF を読むときの補正もここにまとめる (CLAUDE.md の「落とし穴」参照)
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "hardware/model"  # シミュレーション用のモデル (最新版だけが置かれる)
MODEL_FILE = "twin.xml"
DEFAULT_MODEL = MODEL_DIR / MODEL_FILE

HIP_JOINTS = ("hip_R", "hip_L")
WHEEL_JOINTS = ("wheel_R", "wheel_L")
PASSIVE_JOINTS = ("knee_passive_R", "knee_passive_L", "spring_R", "spring_L")
BASE_BODY = "base"
WHEEL_BODIES = ("wheel_R", "wheel_L")
REQUIRED_EQUALITIES = ("loop_D_R", "loop_D_L")


@dataclass
class ModelInfo:
    """MJCF から読んだ、学習に必要な値。"""
    path: pathlib.Path
    total_mass: float
    base_init_pos: np.ndarray          # q=0 (立ち姿勢) でのベース位置 [m]
    hip_range: np.ndarray              # (2, 2) [lo, hi] rad
    hip_torque_limit: np.ndarray       # (2,) N·m (actuator ctrlrange)
    wheel_torque_limit: np.ndarray     # (2,) N·m
    wheel_radius: float                # 車輪の接触形状 (cylinder) の半径 [m]
    track_width: float                 # 左右の車輪中心の間隔 [m]
    springs: list = field(default_factory=list)  # [(joint 名, k, springref)]
    knee_spring: tuple | None = None             # (R, k, Fi, qe, slack): <custom> の knee_spring (片側だけのばね)

    def summary(self):
        return (f"{self.path.relative_to(ROOT)}: mass {self.total_mass:.3f} kg, base z {self.base_init_pos[2]:.4f} m, "
                f"wheel r {self.wheel_radius*1e3:.1f} mm, track {self.track_width*1e3:.1f} mm, "
                f"hip tau {self.hip_torque_limit.tolist()} N·m, wheel tau {self.wheel_torque_limit.tolist()} N·m")


def check_structure(m: mujoco.MjModel):
    """学習コードが前提にしている名前と構造があるか確かめる。"""
    missing = []
    for n in HIP_JOINTS + WHEEL_JOINTS + PASSIVE_JOINTS:
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) < 0:
            missing.append(f"joint {n}")
    for n in HIP_JOINTS + WHEEL_JOINTS:
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) < 0:
            missing.append(f"actuator {n}")
    for n in (BASE_BODY,) + WHEEL_BODIES:
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) < 0:
            missing.append(f"body {n}")
    for n in REQUIRED_EQUALITIES:
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, n)
        if i < 0 or m.eq_type[i] != mujoco.mjtEq.mjEQ_CONNECT:
            missing.append(f"connect {n}")
    if m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        missing.append("freejoint on base")
    if missing:
        raise RuntimeError("モデルの構造が学習コードの前提と違う: " + ", ".join(missing))


def load_info(path=DEFAULT_MODEL) -> ModelInfo:
    path = pathlib.Path(path).resolve()
    m = mujoco.MjModel.from_xml_path(str(path))
    check_structure(m)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def act_limit(n):
        a = m.actuator(n)
        return float(max(abs(a.ctrlrange[0]), abs(a.ctrlrange[1]))) * float(a.gear[0])

    wheel_r = []
    for b in WHEEL_BODIES:
        bid = m.body(b).id
        r = [m.geom_size[g][0] for g in range(m.ngeom)
             if m.geom_bodyid[g] == bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER and m.geom_contype[g]]
        if not r:
            raise RuntimeError(f"{b} に接触用の cylinder がない")
        wheel_r.append(r[0])
    wr, wl = (d.xpos[m.body(b).id] for b in WHEEL_BODIES)

    springs = [(m.joint(j).name, float(m.jnt_stiffness[j]), float(m.qpos_spring[m.jnt_qposadr[j]]))
               for j in range(m.njnt) if m.jnt_stiffness[j] > 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    knee_spring = read_knee_spring(m)

    return ModelInfo(
        path=path,
        total_mass=float(m.body_mass.sum()),
        base_init_pos=d.xpos[m.body(BASE_BODY).id].copy(),
        hip_range=np.array([m.joint(n).range for n in HIP_JOINTS]),
        hip_torque_limit=np.array([act_limit(n) for n in HIP_JOINTS]),
        wheel_torque_limit=np.array([act_limit(n) for n in WHEEL_JOINTS]),
        wheel_radius=float(np.mean(wheel_r)),
        track_width=float(abs(wl[1] - wr[1])),
        springs=springs,
        knee_spring=knee_spring,
    )


def read_knee_spring(m: mujoco.MjModel):
    """<custom><numeric name="knee_spring" data="R k Fi qe slack"/> を読む (無ければ None)。"""
    try:
        return tuple(float(x) for x in m.numeric("knee_spring").data)
    except KeyError:
        return None


CORD_TAKEUP = 0.0005  # m。紐が張り始めてから初張力が全部かかるまでの紐の伸び (下を参照)


def knee_spring_torque(q, p, scale=1.0):
    """膝のばね (引張ばね + 紐) のトルク。紐は立ち姿勢でちょうど張り, 伸ばす側ではたるむ。
    s = R (qe - q) - slack が正の時 R (Fi min(s / CORD_TAKEUP, 1) + k s)。q は knee_passive。numpy でも torch でも使える。
    初張力 Fi は紐が張った瞬間に段で入るが, そのままだと立ち姿勢 (s = 0) で力が 0 と R Fi の間を行き来して膝が細かく震える。
    紐の伸び 0.5 mm (膝で 0.04 rad) の間に Fi を入れて滑らかにする。"""
    R, k, Fi, qe, slack = p
    s = R * (qe - q) - slack
    ramp = (s / CORD_TAKEUP).clip(0, 1) if hasattr(s, "clip") else min(max(s / CORD_TAKEUP, 0.0), 1.0)
    tau = R * (Fi * ramp + k * s) * scale
    return tau * (s > 0)


class MjKneeSpring:
    """MuJoCo で膝のばねを効かせる。mj_step の前に毎回 apply(d) を呼ぶ (qfrc_applied の膝の分を書き換える)。"""

    def __init__(self, m: mujoco.MjModel, scale=1.0):
        self.p = read_knee_spring(m)
        js = [m.joint(f"knee_passive_{s}") for s in "RL"]
        self.qa = np.array([m.jnt_qposadr[j.id] for j in js])
        self.dof = np.array([m.jnt_dofadr[j.id] for j in js])
        self.scale = scale

    def apply(self, d: mujoco.MjData):
        if self.p is not None:
            d.qfrc_applied[self.dof] = knee_spring_torque(d.qpos[self.qa], self.p, self.scale)


def loop_table(path=DEFAULT_MODEL, n=41):
    """hip 角ごとに、ループが閉じる受動関節の角度と車輪中心の位置 (ベース座標) を解いて表にする。

    リセット時に hip をランダムにしても、受動関節を整合した値で置けるようにするため。
    返り値: dict(hip=(n,), {side: dict(knee=(n,), rocker=(n,), wheel=(n, 3))} for side in "RL")
    """
    from scipy.optimize import least_squares
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    out = {}
    for side in "RL":
        hip_j, knee_j, rock_j = (m.joint(f"{p}_{side}") for p in ("hip", "knee_passive", "spring"))
        eq = m.equality(f"loop_D_{side}")
        b1, b2 = eq.obj1id[0] if hasattr(eq.obj1id, "__len__") else eq.obj1id, \
            eq.obj2id[0] if hasattr(eq.obj2id, "__len__") else eq.obj2id
        a1 = np.array(eq.data[:3])
        mujoco.mj_kinematics(m, d)
        pw = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ a1
        a2 = d.xmat[b2].reshape(3, 3).T @ (pw - d.xpos[b2])
        qa = lambda j: m.jnt_qposadr[j.id]
        hips = np.linspace(*m.jnt_range[hip_j.id], n)
        knee, rock, wheel = np.zeros(n), np.zeros(n), np.zeros((n, 3))
        x = np.zeros(2)
        order = np.argsort(np.abs(hips))  # q=0 に近い方から解いて初期値を引き継ぐ

        def resid(x, h):
            d.qpos[:] = m.qpos0
            d.qpos[qa(hip_j)], d.qpos[qa(knee_j)], d.qpos[qa(rock_j)] = h, x[0], x[1]
            mujoco.mj_kinematics(m, d)
            p1 = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ a1
            p2 = d.xpos[b2] + d.xmat[b2].reshape(3, 3) @ a2
            return (p1 - p2)[[0, 2]]

        prev = {}
        for i in order:
            j = min(prev, key=lambda k: abs(hips[k] - hips[i])) if prev else None
            x0 = prev[j] if j is not None else np.zeros(2)
            sol = least_squares(resid, x0, args=(hips[i],), xtol=1e-12, ftol=1e-12)
            if np.abs(sol.fun).max() > 1e-6:
                raise RuntimeError(f"loop が閉じない: side {side}, hip {hips[i]:.3f}")
            prev[i] = sol.x
            knee[i], rock[i] = sol.x
            resid(sol.x, hips[i])
            base = m.body(BASE_BODY).id
            wheel[i] = d.xmat[base].reshape(3, 3).T @ (d.xpos[m.body(f"wheel_{side}").id] - d.xpos[base])
        out[side] = dict(knee=knee, rocker=rock, wheel=wheel)
    out["hip"] = hips
    return out


class GenesisRobot:
    """Genesis のエンティティと、関節インデックス・補正をまとめたもの。scene.build() の前に作る。"""

    def __init__(self, scene, info: ModelInfo):
        import genesis as gs
        self.info = info
        # default_armature=None: armature 未指定の関節に Genesis が 0.1 kg·m² を入れるのを防ぐ
        self.entity = scene.add_entity(gs.morphs.MJCF(file=str(info.path), default_armature=None))

    def post_build(self):
        """scene.build() の後に呼ぶ。"""
        e = self.entity
        dof = lambda names: [e.get_joint(n).dofs_idx_local[0] for n in names]
        self.hip_dofs = dof(HIP_JOINTS)
        self.wheel_dofs = dof(WHEEL_JOINTS)
        self.act_dofs = self.hip_dofs + self.wheel_dofs
        # springref の補正: Genesis のばねは q=0 が中立なので、一定トルク k*springref を足す
        self.spring_dofs = dof([s[0] for s in self.info.springs])
        self.spring_preload = np.array([k * ref for _, k, ref in self.info.springs])
        self.knee_dofs = dof(["knee_passive_R", "knee_passive_L"])
        self.base_link = e.get_link(BASE_BODY)
