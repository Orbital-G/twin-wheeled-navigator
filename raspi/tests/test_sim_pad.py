"""run.py --sim --pad: pygame のコントローラのイベントが Pi と同じ指示になるか (pygame が無ければ飛ばす)。"""
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

pygame = pytest.importorskip("pygame")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from twinpi.config import load_config, policy_path  # noqa: E402
from twinpi.policy import NumpyPolicy  # noqa: E402
from twinpi.sim_pad import PadInput  # noqa: E402


def test_pad_events_to_commands():
    cfg = load_config(None)
    cfg["policy"]["exp"] = "drive_smooth"
    meta = NumpyPolicy(policy_path(cfg)).meta
    pygame.init()
    pygame.display.set_mode((64, 64))
    t = {"now": 0.0}
    pad = PadInput(cfg, meta, lambda: t["now"])
    post = pygame.event.post
    post(pygame.event.Event(pygame.CONTROLLERAXISMOTION, axis=pygame.CONTROLLER_AXIS_LEFTY, value=-32768))
    post(pygame.event.Event(pygame.CONTROLLERAXISMOTION, axis=pygame.CONTROLLER_AXIS_LEFTX, value=32767))
    post(pygame.event.Event(pygame.CONTROLLERAXISMOTION, axis=pygame.CONTROLLER_AXIS_TRIGGERLEFT, value=32767))
    post(pygame.event.Event(pygame.CONTROLLERBUTTONDOWN, button=pygame.CONTROLLER_BUTTON_START))
    post(pygame.event.Event(pygame.CONTROLLERBUTTONDOWN, button=pygame.CONTROLLER_BUTTON_A))
    post(pygame.event.Event(pygame.CONTROLLERBUTTONDOWN, button=pygame.CONTROLLER_BUTTON_B))
    pad.pump()
    out = pad.poll()
    assert {"cmd": "toggle"} in out and {"jump": 1} in out
    cmd = out[-1]
    k = cfg["dualsense"]["slow_ratio"]
    assert cmd["vx"] == pytest.approx(pad.map.vx_max * k, abs=0.01)      # 上に倒すと前
    assert cmd["wz"] == pytest.approx(-pad.map.wz_max * k, abs=0.01)     # 右に倒すと右回り
    assert cmd["h"] == pytest.approx(pad.map.h_lo, abs=1e-3)             # L2 を引き切ると一番低い
    assert pad.sim_actions == ["pickup"]                                 # ○ は起こす (シミュレーションだけ)
    pygame.quit()


def test_no_look_ignores_right_stick():
    """--no-look: 右スティックが壊れて勝手に値を出しても見る向きは動かない。"""
    cfg = load_config(None)
    cfg["policy"]["exp"] = "drive_smooth"
    meta = NumpyPolicy(policy_path(cfg)).meta
    pygame.init()
    pygame.display.set_mode((64, 64))
    for look, moved in ((True, True), (False, False)):
        pad = PadInput(cfg, meta, lambda: 0.0, look=look)
        pygame.event.post(pygame.event.Event(pygame.CONTROLLERAXISMOTION, axis=pygame.CONTROLLER_AXIS_RIGHTX, value=32767))
        pygame.event.post(pygame.event.Event(pygame.CONTROLLERAXISMOTION, axis=pygame.CONTROLLER_AXIS_RIGHTY, value=-32768))
        pad.pump()
        assert bool(pad.right.any()) == moved
    pygame.quit()
