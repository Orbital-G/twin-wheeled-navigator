"""AprilTag (tag36h11) を見つけて位置と向きを出す。Pi のカメラ (Raspberry Pi Camera Rev 1.3, OV5647) を別のスレッドで読む。

OpenCV の aruco (DICT_APRILTAG_36h11) を使う (Pi: sudo apt install python3-opencv python3-picamera2)。
カメラの内部の値 (fx, fy, cx, cy) は config.yaml の nav.camera。測っていなければ画角から決める (仮)。
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from .nav import TagPose


def intrinsics(cam_cfg, hfov_deg=54.0, vfov_deg=41.0):
    w, h = cam_cfg.get("size", [640, 480])
    k = cam_cfg.get("K")
    if k:
        return np.array(k, dtype=np.float64), np.array(cam_cfg.get("dist", [0, 0, 0, 0, 0]), dtype=np.float64)
    fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    fy = (h / 2) / math.tan(math.radians(vfov_deg) / 2)
    return np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]]), np.zeros(5)


class TagDetector:
    def __init__(self, K, dist, tag_size):
        import cv2
        self.cv2 = cv2
        self.K, self.dist, self.s = K, dist, float(tag_size)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        if hasattr(cv2.aruco, "ArucoDetector"):            # OpenCV 4.7 から
            p = cv2.aruco.DetectorParameters()
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
            det = cv2.aruco.ArucoDetector(d, p)
            self._detect = lambda g: det.detectMarkers(g)
        else:                                                # Pi OS bookworm の 4.6
            p = cv2.aruco.DetectorParameters_create()
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
            self._detect = lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)
        h = self.s / 2   # タグの座標: x 右, y 上, z 手前 (見ている側)。角の順は aruco と同じ (左上から時計回り)
        self.obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)

    def __call__(self, img):
        """画像 (グレーか BGR) → [TagPose, ...] (OpenCV のカメラ座標, m)。"""
        cv2 = self.cv2
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect(g)
        out = []
        if ids is None:
            return out
        for c, i in zip(corners, ids.reshape(-1)):
            ok, rvec, tvec = cv2.solvePnP(self.obj, c.reshape(4, 2).astype(np.float64), self.K, self.dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                out.append(TagPose(int(i), cv2.Rodrigues(rvec)[0], tvec.reshape(3)))
        return out


class PiTagCamera:
    """picamera2 で撮り続け, タグを探す (別のスレッド)。poll() は前に呼んでからの [(撮った時刻, [TagPose])]。
    時刻は time.monotonic (RealClock と同じ)。"""

    def __init__(self, nav_cfg, meta_camera):
        from picamera2 import Picamera2
        cc = nav_cfg.get("camera") or {}
        K, dist = intrinsics(cc, meta_camera["hfov_deg"], meta_camera["vfov_deg"])
        self.det = TagDetector(K, dist, nav_cfg["tag_size"])
        w, h = cc.get("size", [640, 480])
        self.cam = Picamera2()
        # 全画角を 2x2 でまとめるモード (OV5647 の 1296x972) から縮める。画角が学習の値と合うように
        cfg = self.cam.create_video_configuration(main={"size": (w, h), "format": "YUV420"},
                                                  raw={"size": (1296, 972)},
                                                  controls={"FrameRate": float(cc.get("fps", 15))})
        self.cam.configure(cfg)
        self.cam.start()
        self.h = h
        self.lock = threading.Lock()
        self.out = []
        self.run = True
        self.fps = 0.0
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        n, t0 = 0, time.monotonic()
        while self.run:
            req = self.cam.capture_request()
            try:
                md = req.get_metadata()
                img = req.make_array("main")[: self.h]          # YUV420 の Y (グレー)
            finally:
                req.release()
            # SensorTimestamp は露光の始まり (ns, CLOCK_BOOTTIME)。ずれは小さいので受け取った時刻から露光の分を引く
            t = time.monotonic() - md.get("ExposureTime", 10000) * 1e-6
            tags = self.det(img)
            with self.lock:
                self.out.append((t, tags))
                self.out = self.out[-10:]
            n += 1
            if n % 30 == 0:
                now = time.monotonic()
                self.fps, t0 = 30 / (now - t0), now

    def poll(self):
        with self.lock:
            out, self.out = self.out, []
        return out

    def close(self):
        self.run = False
        self.th.join(timeout=1.0)
        self.cam.stop()
