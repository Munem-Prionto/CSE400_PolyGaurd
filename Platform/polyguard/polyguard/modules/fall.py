"""Fall detection from a POSE model (people with body key-points).

A pose model such as `yolo11n-pose` / `yolo26n-pose` does not say "fall". It says where each
person's head, shoulders, hips, knees and ankles are. This module turns that into a fall:

  1. every person is followed from frame to frame (same tracker as the danger zone);
  2. a person is "down" when the line from their shoulders to their hips is closer to
     horizontal than vertical AND their box is wide, not tall;
  3. a FALL is raised when someone who was standing is down for `dwell_seconds` (1.5 s by
     default). Someone who sits on a sofa is not down; someone who bends to tie a shoe is not
     down; someone who stays standing never alerts.

Box colours: green = upright, orange = down and counting, red = FALL.
"""
from __future__ import annotations

import math
import time

from .base import Detection, ModuleResult
from .tracking import Tracker
from .model_module import ModelModule

MIN_KP = 0.3   # a key-point below this confidence is ignored


def posture(box, kps, angle_limit=60.0):
    """-> (is_down, torso_angle or None, width/height). Angle: 0 = upright, 90 = lying flat."""
    x1, y1, x2, y2 = box
    aspect = (x2 - x1) / max(y2 - y1, 1.0)
    angle = None
    if kps:
        sh = [kps[i] for i in (5, 6) if kps[i][2] >= MIN_KP]
        hp = [kps[i] for i in (11, 12) if kps[i][2] >= MIN_KP]
        if sh and hp:
            sx, sy = sum(p[0] for p in sh) / len(sh), sum(p[1] for p in sh) / len(sh)
            hx, hy = sum(p[0] for p in hp) / len(hp), sum(p[1] for p in hp) / len(hp)
            angle = math.degrees(math.atan2(abs(sx - hx), abs(sy - hy) + 1e-6))
    if angle is not None:
        down = (angle >= angle_limit and aspect >= 0.8) or (aspect >= 1.5 and angle >= 45.0)
    elif kps:
        down = False   # a person cut off by the edge of the picture (no torso visible): do not guess
    else:
        down = aspect >= 1.4   # a model without key-points: judge by the box shape only
    return down, angle, aspect


class FallModule(ModelModule):
    type_name = "fall"
    EDITABLE = ModelModule.EDITABLE + ("dwell_seconds",)

    def __init__(self, cfg, base_dir, inference=None):
        cfg = dict(cfg)
        cfg.setdefault("conf", 0.35)
        cfg.setdefault("cooldown", 20)
        cfg.setdefault("min_frames", 1)   # the lying timer already filters out flickers
        super().__init__(cfg, base_dir, inference)
        self.dwell_seconds = float(cfg.get("dwell_seconds", 1.5))   # seconds lying before the alert
        self.angle_limit = float(cfg.get("angle_limit", 60.0))
        self.need_upright = bool(cfg.get("need_upright", True))    # must have been standing just before
        self.upright_memory = float(cfg.get("upright_memory", 12.0))
        self.tracker = Tracker()
        self.state = {}      # id -> {"down_since", "upright_at"}
        self.recent_up = []  # [(time, cx, cy, size)] where someone was last seen standing

    def reset_runtime(self):
        super().reset_runtime()
        if hasattr(self, "tracker"):
            self.tracker.reset()
            self.state.clear()
            self.recent_up.clear()

    def to_dict(self):
        d = super().to_dict()
        d["dwell_seconds"] = self.dwell_seconds
        return d

    def _rows(self, frame):
        if hasattr(self.backend, "predict_pose"):
            return self.backend.predict_pose(frame, self.conf)
        return [(*r[:5], None) for r in self.backend.predict(frame, self.conf)]

    def infer(self, frame) -> ModuleResult:
        h, w = frame.shape[:2]
        poly = self._zone_polygon(w, h)
        now = time.time()
        started = time.perf_counter()
        rows = self._rows(frame)
        self.tracker.forget_after = max(1.0, 3.0 * self.infer_ms / 1000.0 + 0.5)
        ids = self.tracker.update([r[:4] for r in rows], now)
        self.recent_up = [r for r in self.recent_up if now - r[0] <= 3.0]

        result, best = ModuleResult(), None
        for (x1, y1, x2, y2, conf, kps), tid in zip(rows, ids):
            cx, cy, size = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
            if poly is not None:
                import cv2
                if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) < 0:
                    continue
            down, angle, _aspect = posture((x1, y1, x2, y2), kps, self.angle_limit)
            st = self.state.get(tid)
            if st is None:
                st = self.state[tid] = {"down_since": None, "upright_at": None}
                if down:  # a new ID that is already down: the tracker lost the standing person while they fell
                    near = [r for r in self.recent_up if math.hypot(r[1] - cx, r[2] - cy) < 1.2 * max(size, r[3])]
                    if near:
                        st["upright_at"] = max(r[0] for r in near)
            if not down:
                st["upright_at"], st["down_since"] = now, None
                self.recent_up.append((now, cx, cy, size))
            elif st["down_since"] is None:
                st["down_since"] = now
            lying = 0.0 if st["down_since"] is None else now - st["down_since"]
            was_up = st["upright_at"] is not None and now - st["upright_at"] - lying <= self.upright_memory
            fall = down and lying >= self.dwell_seconds and (was_up or not self.need_upright)
            pts = tuple(kps) if kps else ()
            if fall:
                det = Detection((x1, y1, x2, y2), "fall", conf, True, True, f"ID {tid} FALL {lying:.1f}s", "alert", pts)
                if best is None or conf > best.conf:
                    best = det
            elif down:
                det = Detection((x1, y1, x2, y2), "person", conf, False, True, f"ID {tid} down {lying:.1f}s", "warn", pts)
            else:
                det = Detection((x1, y1, x2, y2), "person", conf, False, True, f"ID {tid}", "ok", pts)
            result.detections.append(det)

        for tid in [t for t in self.state if t not in self.tracker.tracks]:
            del self.state[tid]
        if best is not None:
            result.alert, result.top_label, result.top_conf = True, "fall", best.conf
        self.count = len(result.detections)
        self.infer_ms = (time.perf_counter() - started) * 1000.0
        return result
