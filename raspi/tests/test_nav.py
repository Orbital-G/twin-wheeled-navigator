"""自律走行 (twinpi/nav.py): タグ → 関門の位置の幾何, 脚の表, 上位の方策の観測の長さ。"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from twinpi.config import ROOT  # noqa: E402
from twinpi.nav import (Camera2Body, GateTracker, LegModel, Navigator, TagPose, compose, gate_from_tag,  # noqa: E402
                        level_rotation, load_course, relative)
from twinpi.policy import NumpyPolicy  # noqa: E402

NAV_NPZ = ROOT / "learning/results/hurdle/policy.npz"
COURSE = {"course": [{"kind": "hurdle", "height": 0.24, "cross": 0.05, "tags": {0: 0.3, 1: -0.3}},
                     {"kind": "jump", "height": 0.03, "cross": 0.09, "tags": {5: [-0.35, 0.1]}}]}


def _tag_in_camera(cam, robot, tag_xyz, lane_yaw):
    """世界 (水平) の タグ (位置, 面は -lane 向き) を, 立っているロボット (x, y, yaw) のカメラの TagPose に。"""
    c, s = math.cos(robot[2]), math.sin(robot[2])
    Rwb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    p_body = Rwb.T @ (np.asarray(tag_xyz) - np.array([robot[0], robot[1], 0.0]))
    p_cam = cam.R.T @ (p_body - cam.pos)
    n_world = -np.array([math.cos(lane_yaw), math.sin(lane_yaw), 0.0])   # 面から手前 (来る方)
    up_world = np.array([0.0, 0.0, 1.0])
    x_world = np.cross(up_world, n_world)
    Rt_world = np.stack([x_world, up_world, n_world], 1)                 # タグの座標: x 右, y 上, z 手前
    R_cam = cam.R.T @ Rwb.T @ Rt_world
    return TagPose(0, R_cam, p_cam)


@pytest.mark.parametrize("robot", [(0.0, 0.0, 0.0), (0.3, -0.2, 0.4), (-0.5, 0.1, -0.7)])
def test_gate_from_tag(robot):
    cam = Camera2Body([0.109, 0.035, 0.017])
    lane_yaw, gate = 0.2, np.array([1.5, 0.3])
    lat, along = 0.3, 0.1
    f = np.array([math.cos(lane_yaw), math.sin(lane_yaw)])
    left = np.array([-f[1], f[0]])
    tag = np.array([*(gate + lat * left + along * f), 0.18])
    tp = _tag_in_camera(cam, robot, tag, lane_yaw)
    got = gate_from_tag(tp, (lat, along), cam, level_rotation([0, 0, -1]))
    want = relative(np.array(robot), np.array([*gate, lane_yaw]))
    assert np.allclose(got, want, atol=1e-9)


def test_tracker_crosses_with_odometry():
    cam = Camera2Body([0.109, 0.035, 0.017])
    tr = GateTracker(load_course(COURSE), cam)
    tp = _tag_in_camera(cam, (0, 0, 0), (1.0, 0.3, 0.18), 0.0)
    tp.id = 0
    assert tr.observe(0.0, [tp], np.zeros(3), level_rotation([0, 0, -1]))
    assert np.allclose(tr.relative(np.zeros(3))[:2], [1.0, 0.0])
    # 1.0 m 進んでも越えていない, 1.06 m で越える
    assert not tr.check_cross(1.0, np.array([1.0, 0.0, 0.0]))
    assert tr.check_cross(1.1, np.array([1.06, 0.0, 0.0]))
    assert tr.target == 1 and tr.pose is None


def test_compose_relative_inverse():
    pose, obj = np.array([0.4, -1.2, 2.5]), np.array([1.0, 0.5, -0.3])
    assert np.allclose(compose(pose, relative(pose, obj)), obj)


@pytest.mark.skipif(not NAV_NPZ.exists(), reason="上位の方策がまだ書き出されていない")
def test_leg_model_and_obs_size():
    pol = NumpyPolicy(NAV_NPZ)
    leg = LegModel(pol.meta)
    h = leg.ride_height(np.zeros(2), [0, 0, -1])
    assert abs(h - pol.meta["nominal_height"]) < 2e-3          # q = 0 は立ち姿勢
    nav = Navigator(pol, COURSE)
    nav.start(0.0)
    out = nav.update(0.01, 0.01, np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(3), np.array([0, 0, -1.0]), 0.0)
    assert out is not None and nav.last_obs.shape[0] == pol.num_obs
    ac = pol.meta["action"]
    e = 1e-9
    assert ac["vx"][0] - e <= out.vx <= ac["vx"][1] + e and ac["height"][0] - e <= out.h <= ac["height"][1] + e
