"""The contract every detection module follows.

A module is one switchable piece of intelligence (fire, package, violence...).
The pipeline only ever calls `load()` and `infer(frame)`, so a new kind of
detector can be added without touching the camera, the pipeline or the UI.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field


@dataclass
class Detection:
    box: tuple          # (x1, y1, x2, y2) in pixels of the full frame
    label: str
    conf: float
    alert: bool = True  # False = shown on screen but does not raise an alert
    in_zone: bool = True
    text: str = ""      # optional label to draw instead of "class 87%"
    tone: str = ""      # optional colour: "ok" (green), "warn" (orange), "alert" (red)
    kps: tuple = ()     # optional body key-points [(x, y, confidence) x 17] drawn as a skeleton


@dataclass
class ModuleResult:
    detections: list = field(default_factory=list)
    banner: str = ""        # one-line text for whole-frame (classification) results
    alert: bool = False     # does this frame contain something worth alerting on?
    top_label: str = ""
    top_conf: float = 0.0
    ts: float = field(default_factory=time.time)


# Status values shown in the dashboard
MISSING, IDLE, LOADING, READY, ERROR = "missing", "idle", "loading", "ready", "error"


class DetectionModule:
    type_name = "base"

    # Settings the dashboard may change; these are what gets saved to data/state.json
    EDITABLE = ("name", "enabled", "conf", "alert_classes", "zone", "cooldown", "min_frames", "crop_to_zone")

    def __init__(self, cfg: dict, base_dir: str, inference: dict | None = None):
        inference = inference or {}
        self.base_dir = base_dir
        self.key = cfg["key"]
        self.name = cfg.get("name") or self.key.replace("_", " ").title()
        self.weights = cfg.get("weights", "")
        self.fallback_weights = cfg.get("fallback_weights", "")
        self.color = cfg.get("color", "#3aa0ff")
        self.imgsz = int(cfg.get("imgsz", inference.get("imgsz", 640)))
        self.device = str(cfg.get("device", inference.get("device", "auto")))

        # live settings
        self.enabled = bool(cfg.get("enabled", False))
        self.conf = float(cfg.get("conf", 0.5))
        self.cooldown = float(cfg.get("cooldown", 15))
        self.min_frames = int(cfg.get("min_frames", 3))
        self.zone = cfg.get("zone") or []                # [[x, y], ...] as 0..1 fractions of the frame
        self.aliases = [str(a).strip().lower() for a in (cfg.get("aliases") or []) if str(a).strip()]
        self.alert_classes = cfg.get("alert_classes")    # None = choose automatically
        self.crop_to_zone = bool(cfg.get("crop_to_zone", False))
        self.require_zone = bool(cfg.get("require_zone", False))

        # runtime state
        self.status = IDLE
        self.error = ""
        self.task = ""
        self.class_names: list[str] = []
        self.infer_ms = 0.0
        self.rate = 0.0          # frames analysed per second
        self.count = 0
        self.streak = 0
        self.alerting = False
        self.last_event = 0.0

    # ------------------------------------------------------- to implement
    def load(self):
        raise NotImplementedError

    def infer(self, frame) -> ModuleResult:
        raise NotImplementedError

    def effective_alert_classes(self) -> list[str]:
        return list(self.alert_classes or [])

    # ------------------------------------------------------------ helpers
    def alias_paths(self) -> list:
        """Other file names this slot accepts (config `aliases`), as full paths in models/."""
        folder = os.path.dirname(self.resolve(self.weights)) if self.weights else os.path.join(self.base_dir, "models")
        return [os.path.join(folder, f"{a}.pt") for a in (getattr(self, "aliases", None) or [])]

    def resolve(self, path: str) -> str:
        if not path:
            return ""
        return path if os.path.isabs(path) else os.path.join(self.base_dir, path)

    def weights_path(self) -> str:
        """The file that will actually be loaded ('' if there is none yet)."""
        main = self.resolve(self.weights)
        if main and os.path.isfile(main):
            return main
        for alt in self.alias_paths():          # e.g. models/theftguard.pt for the shoplifting slot
            if os.path.isfile(alt):
                return alt
        if self.fallback_weights:
            return self.resolve(self.fallback_weights)  # may be auto-downloaded on first use
        return ""

    def refresh_availability(self):
        if self.status in (LOADING, READY):
            return
        if not self.weights_path():
            self.status = MISSING
            self.enabled = False
        elif self.status == MISSING:
            self.status = IDLE

    def unload(self):
        self.status = IDLE
        self.error = ""
        self.task = ""
        self.class_names = []
        self.reset_runtime()
        self.refresh_availability()

    def reset_runtime(self):
        self.streak = 0
        self.alerting = False
        self.count = 0

    def register(self, alert: bool, now: float) -> bool:
        """Feed one frame's verdict; returns True when a new alert event should fire.

        A detection has to persist for `min_frames` passes (cuts one-frame false
        alarms) and events are spaced at least `cooldown` seconds apart.
        """
        # "min_frames" passes, but never more than about 2.5 s worth: a heavy model that needs
        # a second per frame would otherwise take far too long to confirm what it sees.
        need = self.min_frames
        if self.infer_ms > 0:
            need = max(1, min(need, int(2500.0 / self.infer_ms) + 1))
        if alert:
            # a little memory so a one-frame miss does not end the alert (none when one pass is enough)
            self.streak = min(self.streak + 1, need + (2 if need > 1 else 0))
        else:
            self.streak = max(self.streak - 1, 0)
        self.alerting = self.streak >= need
        if self.alerting and alert and now - self.last_event >= self.cooldown:
            self.last_event = now
            return True
        return False

    def hint(self) -> str:
        if self.status == MISSING:
            return f"No model file yet - upload {os.path.basename(self.weights) or 'a .pt file'}"
        if self.status == ERROR:
            return self.error
        if self.status == LOADING:
            return "Loading model..."
        if self.require_zone and len(self.zone) < 3:
            return "Draw a zone on the video to arm this module"
        return ""

    def settings(self) -> dict:
        return {k: getattr(self, k) for k in self.EDITABLE}

    def to_dict(self) -> dict:
        path = self.weights_path()
        return {
            "key": self.key,
            "name": self.name,
            "type": self.type_name,
            "color": self.color,
            "enabled": self.enabled,
            "status": self.status,
            "hint": self.hint(),
            "weights": os.path.basename(path or self.weights),
            "task": self.task,
            "class_names": self.class_names,
            "alert_classes": self.effective_alert_classes(),
            "conf": round(self.conf, 2),
            "cooldown": self.cooldown,
            "min_frames": self.min_frames,
            "zone": self.zone,
            "crop_to_zone": self.crop_to_zone,
            "require_zone": self.require_zone,
            "infer_ms": round(self.infer_ms, 1),
            "rate": round(self.rate, 1),
            "count": self.count,
            "alerting": self.alerting and self.enabled,
        }
