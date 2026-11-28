"""Danger-zone module: alert when a person STAYS inside a zone you drew.

Same logic as the project's danger-zone notebook:
  * a person detector finds people (a standard pretrained YOLO by default);
  * every person is followed from frame to frame and gets an ID;
  * a person counts as "inside" when their body point (centre, or feet) is in the zone;
  * the alert fires only after the same person has been inside for
    `dwell_seconds` (3 s by default), so someone just walking past is ignored.

Box colours: green = outside, orange = inside and counting, red = DANGER.
"""
from __future__ import annotations

import time

import cv2

from .base import Detection, ModuleResult
from .model_module import ModelModule
from .tracking import Tracker, _iou  # noqa: F401  (Tracker used to live in this file)


class DangerZoneModule(ModelModule):
    type_name = "zone"
    anchor = "center"

    EDITABLE = ModelModule.EDITABLE + ("dwell_seconds", "anchor")

    def __init__(self, cfg, base_dir, inference=None):
        cfg = dict(cfg)
        cfg.setdefault("require_zone", True)
        cfg.setdefault("classes", ["person"])
        cfg.setdefault("min_frames", 1)   # the dwell timer already filters out flickers
        super().__init__(cfg, base_dir, inference)
        self.dwell_seconds = float(cfg.get("dwell_seconds", 3.0))
        self.tracker = Tracker()
        self.inside_since = {}

    def reset_runtime(self):
        super().reset_runtime()
        if hasattr(self, "tracker"):
            self.tracker.reset()
            self.inside_since.clear()

    def to_dict(self):
        d = super().to_dict()
        d.update({"dwell_seconds": self.dwell_seconds, "anchor": self.anchor})
        return d

    def infer(self, frame) -> ModuleResult:
        h, w = frame.shape[:2]
        poly = self._zone_polygon(w, h)
        watched = set(self.class_names)
        now = time.time()

        started = time.perf_counter()
        rows = [r for r in self.backend.predict(frame, self.conf) if not self.watch_classes or r[5] in watched]
        # on a slow CPU one pass can take a second or more: remember people for several passes
        self.tracker.forget_after = max(1.0, 3.0 * self.infer_ms / 1000.0 + 0.5)
        ids = self.tracker.update([r[:4] for r in rows], now)

        result = ModuleResult()
        best = None
        for (x1, y1, x2, y2, conf, label), tid in zip(rows, ids):
            inside = False
            if poly is not None:
                px = (x1 + x2) / 2.0
                py = y2 if self.anchor == "bottom" else (y1 + y2) / 2.0
                inside = cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0
            if inside:
                dwell = now - self.inside_since.setdefault(tid, now)
                danger = dwell >= self.dwell_seconds
                det = Detection((x1, y1, x2, y2), label, conf, danger, True,
                                f"ID {tid} DANGER {dwell:.1f}s" if danger else f"ID {tid} inside {dwell:.1f}s",
                                "alert" if danger else "warn")
                if danger and (best is None or conf > best.conf):
                    best = det
            else:
                self.inside_since.pop(tid, None)
                det = Detection((x1, y1, x2, y2), label, conf, False, False, f"ID {tid}", "ok")
            result.detections.append(det)

        for tid in [t for t in self.inside_since if t not in self.tracker.tracks]:
            del self.inside_since[tid]   # that person left the picture

        if best is not None:
            result.alert, result.top_label, result.top_conf = True, best.label, best.conf
        self.count = sum(1 for d in result.detections if d.in_zone)
        self.infer_ms = (time.perf_counter() - started) * 1000.0
        return result
