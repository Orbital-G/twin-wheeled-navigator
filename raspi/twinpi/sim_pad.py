"""Mac のシミュレーションを PS5 のコントローラ (DualSense) で動かす (run.py --sim --pad)。発表会のデモ用。

Pi のコード (controller, robot, mks) はそのまま使い, MuJoCo を実時間で回して pygame の窓に映す。
コントローラは pygame (SDL) で読み, Pi と同じ割り当て (gamepad.py の DualSenseMapper) に通す。
Mac とは Bluetooth (システム設定 → Bluetooth で PS + Create を長押し) か USB でつなぐ。

Pi と同じ操作:
  OPTIONS  開始 / 停止      左スティック  前後と旋回      R1  速く
  L2       しゃがむ          十字 ↑↓      車高             L1  車高を戻す
  ×        ジャンプ          △            自律走行 (--nav の時)
シミュレーションだけの操作:
  ○        起こして手で持つ (転んだ時。持っている間に OPTIONS で開始すると手を離す)
  □        前から押す
画面: 右上に顔のカメラ, 左上 (状態の下) に各モータの電流の見込み (関節トルク / (減速比 x トルク定数))
  右スティック  見る向き (--no-look で使わない。壊れたコントローラ用)      R2  引いて広く映す      PS  終わる
  R3 (右スティックの押し込み)  後ろから追いかけるカメラ ⇔ ふつうのカメラ
キーボード (コントローラが無い時): 矢印 = 左スティック, Shift = R1, Space = ×, Enter = OPTIONS, C = L2,
  PageUp / PageDown = 十字 ↑↓, L = L1, R = ○, P = □, N = △, V = R3, F = 全画面, Esc = 終わる
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time

import numpy as np

from .gamepad import (ABS_HAT0Y, ABS_X, ABS_Y, ABS_Z, BTN_EAST, BTN_MODE, BTN_NORTH, BTN_SELECT, BTN_SOUTH,
                      BTN_START, BTN_TL, BTN_TR, BTN_WEST, EV_ABS, EV_KEY, DualSenseMapper)

STATE_COLOR = {"RUNNING": (40, 200, 70), "IDLE": (60, 120, 255), "NEED_CALIB": (255, 160, 0), "INIT": (180, 180, 180),
               "ESTOP": (230, 40, 40), "FAULT": (230, 40, 40)}
STATE_JA = {"INIT": "起動中", "NEED_CALIB": "キャリブ中", "IDLE": "停止 (OPTIONS で開始)", "RUNNING": "走行中",
            "ESTOP": "緊急停止", "FAULT": "異常"}
FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"


class PadInput:
    """pygame のコントローラとキーボード → Pi と同じ指示 (DualSense.poll と同じ形)。シミュレーションだけの操作は sim_actions に溜める。"""

    def __init__(self, cfg, meta, clock, look=True):
        import pygame
        import pygame._sdl2.controller as sdlc
        self.pg, self.sdlc = pygame, sdlc
        sdlc.init()
        self.map = DualSenseMapper(cfg, meta)
        self.clock = clock
        self.period = 1.0 / float(cfg["dualsense"]["send_hz"])
        self.t_send = -1e9
        self.pads = {}
        self.sim_actions = []
        self.right = np.zeros(2)          # 右スティック (見る向き)
        self.look = look                  # False なら右スティックを読まない (壊れて勝手に値が出る時)
        self.zoom = 0.0                   # R2 (0〜1, 引いて広く映す)
        self.chase = False                # R3: 後ろから追いかけるカメラ
        self.quit = False
        self.fullscreen = False
        C = pygame
        self.btn = {C.CONTROLLER_BUTTON_A: BTN_SOUTH, C.CONTROLLER_BUTTON_B: BTN_EAST, C.CONTROLLER_BUTTON_X: BTN_WEST,
                    C.CONTROLLER_BUTTON_Y: BTN_NORTH, C.CONTROLLER_BUTTON_LEFTSHOULDER: BTN_TL,
                    C.CONTROLLER_BUTTON_RIGHTSHOULDER: BTN_TR, C.CONTROLLER_BUTTON_BACK: BTN_SELECT,
                    C.CONTROLLER_BUTTON_START: BTN_START, C.CONTROLLER_BUTTON_GUIDE: BTN_MODE}
        self.keys_btn = {C.K_SPACE: BTN_SOUTH, C.K_RETURN: BTN_START, C.K_r: BTN_EAST, C.K_p: BTN_WEST, C.K_l: BTN_TL,
                         C.K_n: BTN_NORTH, C.K_LSHIFT: BTN_TR, C.K_RSHIFT: BTN_TR}
        for i in range(sdlc.get_count()):
            self._add(i)

    @property
    def connected(self):
        return bool(self.pads)

    def _add(self, index):
        try:
            if self.sdlc.is_controller(index):
                c = self.sdlc.Controller(index)
                iid = c.as_joystick().get_instance_id()
                if iid in self.pads:      # 起動時に開いたものに, つながった知らせがもう一度来る
                    return
                self.pads[iid] = c
                print(f"[pad] つながった: {c.name}", flush=True)
        except Exception as e:  # noqa: BLE001
            print("[pad] 開けない:", e)

    def _key(self, code, down):
        m = self.map
        m.handle(EV_KEY, code, 1 if down else 0)
        if down and code == BTN_EAST:
            self.sim_actions.append("pickup")
        elif down and code == BTN_WEST:
            self.sim_actions.append("push")
        elif down and code == BTN_MODE:
            self.quit = True

    def _keyboard_sticks(self):
        k = self.pg.key.get_pressed()
        C = self.pg
        x = 128 + 127 * (int(k[C.K_RIGHT]) - int(k[C.K_LEFT]))
        y = 128 + 127 * (int(k[C.K_DOWN]) - int(k[C.K_UP]))
        self.map.handle(EV_ABS, ABS_X, x)
        self.map.handle(EV_ABS, ABS_Y, y)
        self.map.handle(EV_ABS, ABS_Z, 255 if k[C.K_c] else 0)

    def pump(self):
        """pygame のイベントを読む (毎フレーム, 窓の主のスレッドで)。"""
        pg = self.pg
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                self.quit = True
            elif ev.type == pg.CONTROLLERDEVICEADDED:
                self._add(ev.device_index)
            elif ev.type == pg.CONTROLLERDEVICEREMOVED:
                self.pads.pop(ev.instance_id, None)
                print("[pad] 切れた", flush=True)
                self.map.keys.clear()
                self.map.abs.update({ABS_X: 128, ABS_Y: 128, ABS_Z: 0})
            elif ev.type == pg.CONTROLLERAXISMOTION:
                v = ev.value
                if ev.axis == pg.CONTROLLER_AXIS_LEFTX:
                    self.map.handle(EV_ABS, ABS_X, int((v + 32768) / 257))
                elif ev.axis == pg.CONTROLLER_AXIS_LEFTY:
                    self.map.handle(EV_ABS, ABS_Y, int((v + 32768) / 257))
                elif ev.axis == pg.CONTROLLER_AXIS_TRIGGERLEFT:
                    self.map.handle(EV_ABS, ABS_Z, int(max(v, 0) / 128.5))
                elif ev.axis == pg.CONTROLLER_AXIS_TRIGGERRIGHT:
                    self.zoom = max(v, 0) / 32767.0
                elif ev.axis in (pg.CONTROLLER_AXIS_RIGHTX, pg.CONTROLLER_AXIS_RIGHTY) and not self.look:
                    pass
                elif ev.axis == pg.CONTROLLER_AXIS_RIGHTX:
                    self.right[0] = v / 32767.0
                elif ev.axis == pg.CONTROLLER_AXIS_RIGHTY:
                    self.right[1] = v / 32767.0
            elif ev.type in (pg.CONTROLLERBUTTONDOWN, pg.CONTROLLERBUTTONUP):
                down = ev.type == pg.CONTROLLERBUTTONDOWN
                if ev.button == pg.CONTROLLER_BUTTON_DPAD_UP and down:
                    self.map.handle(EV_ABS, ABS_HAT0Y, -1)
                elif ev.button == pg.CONTROLLER_BUTTON_DPAD_DOWN and down:
                    self.map.handle(EV_ABS, ABS_HAT0Y, 1)
                elif ev.button == pg.CONTROLLER_BUTTON_RIGHTSTICK and down:
                    self.chase = not self.chase
                elif ev.button in self.btn:
                    self._key(self.btn[ev.button], down)
            elif ev.type in (pg.KEYDOWN, pg.KEYUP):
                down = ev.type == pg.KEYDOWN
                if down and ev.key in (pg.K_ESCAPE, pg.K_q):
                    self.quit = True
                elif down and ev.key == pg.K_f:
                    self.fullscreen = not self.fullscreen
                elif down and ev.key == pg.K_v:
                    self.chase = not self.chase
                elif down and ev.key == pg.K_PAGEUP:
                    self.map.handle(EV_ABS, ABS_HAT0Y, -1)
                elif down and ev.key == pg.K_PAGEDOWN:
                    self.map.handle(EV_ABS, ABS_HAT0Y, 1)
                elif ev.key in self.keys_btn:
                    self._key(self.keys_btn[ev.key], down)
                if ev.key in (pg.K_UP, pg.K_DOWN, pg.K_LEFT, pg.K_RIGHT, pg.K_c):
                    self._keyboard_sticks()

    def rumble(self, low, high, ms):
        # OpenCV (--nav) も中に SDL を持っていて振動のクラスの名前がぶつかる (objc の警告)。落ちないように振動させない
        if "cv2" in sys.modules:
            return
        for c in self.pads.values():
            try:
                c.rumble(low, high, ms)
            except Exception:  # noqa: BLE001
                pass

    # Controller から見た入口 (DualSense と同じ)
    def poll(self):
        out = self.map.take_events()
        now = self.clock()
        if now - self.t_send >= self.period:
            self.t_send = now
            out.append(self.map.command())
        return out

    def reply(self, obj):
        pass

    def close(self):
        pass


def _upright_hold(world):
    """今いる所で胴体を起こして持つ (向きは今の進行方向のまま)。"""
    R = world.d.xmat[world.base].reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    p = world.d.qpos[:3].copy()
    p[2] = world.m.body_pos[world.base][2] + 0.002
    world.hold_pose = (p, np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]))
    world.hold = True


def run_sim_pad(cfg, policy, nav_pol=None, seed=0, size=(1280, 720), fullscreen=False, look=True):
    import mujoco
    import pygame

    from .controller import Controller
    from .scenario import FULL, InjectCommands, Scenario
    from .sim import make_sim_robot

    tmp = tempfile.mkdtemp(prefix="twin_sim_")
    cfg = dict(cfg)
    cfg["calibration"] = dict(cfg["calibration"], file=os.path.join(tmp, "calib.yaml"))
    course = None
    if nav_pol is not None:
        from .sim_course import COURSE
        course = COURSE
    robot, world, clock = make_sim_robot(cfg, policy.meta, seed=seed, course=course, face_camera=True)

    pygame.init()
    W, H = size
    flags = pygame.FULLSCREEN if fullscreen else 0
    screen = pygame.display.set_mode((W, H), flags)
    pygame.display.set_caption("TWIN シミュレーション (DualSense)")
    pad = PadInput(cfg, policy.meta, clock.now, look=look)
    pad.fullscreen = fullscreen

    nav = camera = None
    if nav_pol is not None:
        from .nav import Navigator
        from .sim_course import SimTagCamera
        nav_cfg = dict(cfg["nav"], course=world.course.nav_course, tag_size=course["tag_size"],
                       camera=dict(cfg["nav"].get("camera") or {}, pitch_deg=0.0))
        camera = SimTagCamera(world, course["tag_size"])
        nav = Navigator(nav_pol, nav_cfg, camera=camera)
    face = FaceView(world, camera, nav)
    ctrl = Controller(cfg, policy, robot, pad, clock, verbose=True, nav=nav)
    # 起動の手順 (持つ → 脚を縮めてキャリブのボタンを 3 秒) は自動で。あとは OPTIONS で開始
    boot = Scenario(FULL[:5], world, robot.gpio.mock, InjectCommands())

    world.m.vis.global_.offwidth = max(world.m.vis.global_.offwidth, W)
    world.m.vis.global_.offheight = max(world.m.vis.global_.offheight, H)
    renderer = mujoco.Renderer(world.m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = world.base
    dist0 = 1.6 if nav_pol is not None else 1.1
    cam.distance, cam.elevation, cam.azimuth = dist0, -18, 135
    f_big, f_small = pygame.font.Font(FONT, 26), pygame.font.Font(FONT, 18)
    tick = pygame.time.Clock()

    t_wall0 = time.perf_counter()
    prev_state, was_jump, release_at = None, False, None
    from .sim import sim_config
    amps = MotorAmps(sim_config(cfg))
    while not pad.quit:
        pad.pump()
        if pad.fullscreen != bool(screen.get_flags() & pygame.FULLSCREEN):
            screen = pygame.display.set_mode((W, H), pygame.FULLSCREEN if pad.fullscreen else 0)
        for act in pad.sim_actions:
            if act == "pickup":
                if ctrl.state == "RUNNING":
                    pad.map.events.append({"cmd": "stop"})
                _upright_hold(world)
            elif act == "push":
                R = world.d.xmat[world.base].reshape(3, 3)
                world.push(-4.0 * R[:, 0], 0.1)
        pad.sim_actions.clear()
        # 見る向き (右スティック)
        dt_f = min(tick.get_time() / 1000.0, 0.1)
        if pad.chase:   # R3: ロボットの真後ろから進む向きを見る (向きに少し遅れてついていく)
            R = world.d.xmat[world.base].reshape(3, 3)
            yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            err = (yaw - cam.azimuth + 180.0) % 360.0 - 180.0
            cam.azimuth += err * min(1.0, 4.0 * dt_f)
            cam.elevation += (-15.0 - cam.elevation) * min(1.0, 4.0 * dt_f)
        else:
            cam.azimuth -= 90.0 * pad.right[0] * dt_f if abs(pad.right[0]) > 0.15 else 0.0
            if abs(pad.right[1]) > 0.15:
                cam.elevation = float(np.clip(cam.elevation + 60.0 * pad.right[1] * dt_f, -80, -3))
        cam.distance = dist0 * (1.0 + 1.5 * pad.zoom)

        # 実時間に追いつくまで進める (遅れが大きい時は 0.1 s だけ)
        target = time.perf_counter() - t_wall0
        if target - world.t > 0.1:
            t_wall0 += target - world.t - 0.1
            target = world.t + 0.1
        while world.t < target:
            boot.apply(world.t, ctrl.state)
            ctrl.step()
            amps.add(world.motor_currents())
            if ctrl.state == "RUNNING" and world.hold:
                release_at = release_at if release_at is not None else world.t + 0.2
                if world.t >= release_at:      # 動き出したら手を離す
                    world.hold, release_at = False, None
            clock.sleep_until((math.floor(world.t / ctrl.dt + 1e-6) + 1) * ctrl.dt)
        jp = ctrl.jump_phase(world.t) > 0
        if jp and not was_jump:
            pad.rumble(0.3, 0.6, 150)
        was_jump = jp
        if prev_state == "RUNNING" and ctrl.state != "RUNNING":
            pad.rumble(1.0, 1.0, 400)
        prev_state = ctrl.state

        renderer.update_scene(world.d, cam)
        img = renderer.render()
        surf = pygame.image.frombuffer(img.tobytes(), (W, H), "RGB")
        screen.blit(surf, (0, 0))
        amps.frame(tick.get_time() / 1000.0)
        face.update()
        _hud(screen, f_big, f_small, ctrl, world, pad, nav, face, amps)
        pygame.display.flip()
        tick.tick(60)
    pygame.quit()
    return ctrl


class FaceView:
    """顔のカメラの画像 (操作している時も出す)。--nav の時はタグを探しているカメラ (SimTagCamera) の画像と見つけたタグ,
    そうでなければ自分で 15 fps で描く。"""

    def __init__(self, world, tag_camera=None, nav=None, fps=15.0, size=(640, 480)):
        import mujoco
        self.world, self.tag_camera, self.nav = world, tag_camera, nav
        self.img, self.tags, self.K = None, [], None
        if tag_camera is None:
            m = world.m
            m.vis.map.znear = 0.03 / m.stat.extent       # 顔の部品を写さない (SimTagCamera と同じ)
            self.cam = m.camera("face").id
            self.renderer = mujoco.Renderer(m, size[1], size[0])
            self.dt, self.t_next = 1.0 / fps, 0.0

    def update(self):
        if self.tag_camera is not None:
            c = self.tag_camera
            if not self.nav.active:     # 自律走行の間は Navigator が描いて探す。手で操作している間はここで (結果は捨てる)
                c.poll()
            self.img, self.tags, self.K = c.last_img, c.last_tags, c.K
        elif self.world.t >= self.t_next:
            self.t_next = self.world.t + self.dt
            self.renderer.update_scene(self.world.d, camera=self.cam)
            self.img = self.renderer.render().copy()


class MotorAmps:
    """各モータの電流の見込み (A)。表示の 1 コマの間の実効値と, ゆっくり下がる最大値。"""
    NAMES = [("hip_R", "股関節 R"), ("hip_L", "股関節 L"), ("wheel_R", "車輪 R"), ("wheel_L", "車輪 L")]
    MKS_A = 6.0      # MKS ESP32 FOC の 1 相の目安 (ファームの M0_ALIGN_V の説明と同じ)

    def __init__(self, cfg):
        self.i_max = {k: float(cfg["mks"][k.split("_")[0]]["i_max"]) for k, _ in self.NAMES}
        self.sq = {k: 0.0 for k, _ in self.NAMES}
        self.n = 0
        self.rms = {k: 0.0 for k, _ in self.NAMES}
        self.peak = {k: 0.0 for k, _ in self.NAMES}

    def add(self, cur):
        for k in self.sq:
            self.sq[k] += cur.get(k, 0.0) ** 2
        self.n += 1

    def frame(self, dt):
        if self.n:
            for k in self.sq:
                self.rms[k] = math.sqrt(self.sq[k] / self.n)
                self.sq[k] = 0.0
            self.n = 0
        for k in self.peak:
            self.peak[k] = max(self.rms[k], self.peak[k] - 4.0 * dt)   # 1 秒に 4 A ずつ下がる


def _draw_amps(screen, font, amps, x, y, w=440):
    import pygame
    pygame.draw.rect(screen, (0, 0, 0), (x, y, w, 32 + 30 * len(amps.NAMES) + 4))
    screen.blit(font.render("モータの電流", True, (255, 255, 255)), (x + 8, y + 4))
    bx, bw = x + 92, w - 92 - 82
    for k, (key, label) in enumerate(amps.NAMES):
        yy = y + 32 + 30 * k
        a, pk, im = amps.rms[key], amps.peak[key], amps.i_max[key]
        col = (230, 50, 40) if a > amps.MKS_A else (240, 170, 40) if a > 0.5 * min(im, amps.MKS_A) else (60, 200, 90)
        screen.blit(font.render(label, True, (230, 230, 230)), (x + 8, yy))
        pygame.draw.rect(screen, (70, 70, 70), (bx, yy + 4, bw, 16))
        pygame.draw.rect(screen, col, (bx, yy + 4, int(bw * min(a / im, 1.0)), 16))
        px = bx + int(bw * min(pk / im, 1.0))
        pygame.draw.line(screen, (255, 255, 255), (px, yy + 2), (px, yy + 21), 2)      # 最大値
        if im > amps.MKS_A:                                                              # MKS の目安
            mx = bx + int(bw * amps.MKS_A / im)
            pygame.draw.line(screen, (230, 50, 40), (mx, yy + 2), (mx, yy + 21), 1)
        screen.blit(font.render(f"{a:4.1f}[A]", True, (230, 230, 230)), (bx + bw + 10, yy))


def _hud(screen, f_big, f_small, ctrl, world, pad, nav, face, amps):
    import pygame
    W, H = screen.get_size()
    st = ctrl.state
    col = STATE_COLOR.get(st, (255, 255, 255))
    pygame.draw.rect(screen, col, (16, 16, 18, 34))
    text = STATE_JA.get(st, st)
    if world.hold and st != "RUNNING":
        text += "   (手で持っている)"
    if nav is not None and nav.active:
        text += "   自律走行"
    screen.blit(f_big.render(text, True, (255, 255, 255), (0, 0, 0)), (42, 16))
    vb, wb = world.base_vel_body()
    lines = [f"指令  前後 {ctrl.cmd[0]:+.2f} m/s   旋回 {ctrl.cmd[1]:+.2f} rad/s   車高 {ctrl.h_cmd * 100:.1f} cm",
             f"実際  前後 {vb[0]:+.2f} m/s   旋回 {wb[2]:+.2f} rad/s   車高 {world.base_height() * 100:.1f} cm"]
    for k, line in enumerate(lines):
        screen.blit(f_small.render(line, True, (255, 255, 255), (0, 0, 0)), (16, 58 + 26 * k))
    pad_txt = "コントローラ: つながっている" if pad.connected else "コントローラ: なし (キーボードで操作できる)"
    screen.blit(f_small.render(pad_txt, True, (200, 200, 200), (0, 0, 0)), (16, 110))
    helps = ["OPTIONS 開始/停止   左スティック 移動   R1 速く   L2 しゃがむ   十字 車高   L1 車高を戻す   × ジャンプ",
             "○ 起こす   □ 押す" + ("   右スティック 見る向き" if pad.look else "") + "   R2 広く"
             + ("   R3 カメラ: 後ろから" if not pad.chase else "   R3 カメラ: ふつう") + ("   △ 自律走行" if nav is not None else "")
             + "   PS 終わる"]
    for k, s in enumerate(helps):
        screen.blit(f_small.render(s, True, (230, 230, 230), (0, 0, 0)), (16, H - 56 + 26 * k))
    fw, fh = 461, 346                                         # 顔のカメラ (前の 256 x 192 の 1.8 倍)
    fx, fy = W - fw - 16, 16
    if face.img is not None:
        img = face.img
        v = pygame.image.frombuffer(np.ascontiguousarray(img).tobytes(), img.shape[1::-1], "RGB")
        screen.blit(pygame.transform.smoothscale(v, (fw, fh)), (fx, fy))
        for tg in face.tags:                                  # 見つけたタグ (--nav)
            uv = face.K @ tg.t
            if uv[2] > 0:
                u, w_ = fx + int(uv[0] / uv[2] * fw / img.shape[1]), fy + int(uv[1] / uv[2] * fh / img.shape[0])
                pygame.draw.circle(screen, (0, 255, 0), (u, w_), 14, 3)
                screen.blit(f_small.render(str(tg.id), True, (0, 255, 0)), (u + 16, w_ - 10))
        pygame.draw.rect(screen, (255, 255, 255), (fx, fy, fw, fh), 2)
        screen.blit(f_small.render("顔のカメラ", True, (255, 255, 255), (0, 0, 0)), (fx + 6, fy + 4))
    _draw_amps(screen, f_small, amps, 16, 142, w=fw)              # 左上 (状態と指令の下)
