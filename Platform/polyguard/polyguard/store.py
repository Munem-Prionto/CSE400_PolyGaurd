"""Configuration: config.yaml (written by you) + data/state.json (written by the dashboard)."""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import time

import yaml

DEFAULTS = {
    "server": {"host": "127.0.0.1", "port": 8000, "open_browser": True},
    "camera": {"source": 0, "loop_file": True, "max_width": 1280},
    "inference": {"device": "auto", "imgsz": 0},
    "stream": {"fps": 15, "jpeg_quality": 78},
    "modules": [],
}

STOCK_WEIGHTS = re.compile(r"^yolo(v?\d+)[nsmlx](-(cls|seg|pose|obb))?\.pt$")

PALETTE = ["#33c9a7", "#b07cff", "#ff8f3d", "#5fd35f", "#ff6fae", "#42c6ff"]


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return slug or "module"


def load_config(base_dir: str) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    path = os.path.join(base_dir, "config.yaml")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        for section, value in user.items():
            if isinstance(value, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(value)
            else:
                cfg[section] = value
    cfg["modules"] = cfg.get("modules") or []
    return cfg


def discover_modules(base_dir: str, module_cfgs: list, min_age: float = 0.0) -> list:
    """Every .pt in models/ that no configured module uses becomes its own module.

    `min_age` (seconds) skips files that were written to a moment ago, i.e. are
    probably still being copied.
    """
    models_dir = os.path.join(base_dir, "models")
    if not os.path.isdir(models_dir):
        return []
    used = set()
    for m in module_cfgs:
        for field in ("weights", "fallback_weights"):
            if m.get(field):
                used.add(os.path.normcase(os.path.abspath(os.path.join(base_dir, m[field]))))
        for alias in m.get("aliases") or []:
            used.add(os.path.normcase(os.path.abspath(os.path.join(models_dir, f"{str(alias).strip().lower()}.pt"))))
        for alt in m.get("alias_paths") or []:
            used.add(os.path.normcase(os.path.abspath(alt)))
    keys = {m["key"] for m in module_cfgs}
    found = []
    for name in sorted(os.listdir(models_dir)):
        if not name.lower().endswith((".pt", ".pth")):
            continue
        if STOCK_WEIGHTS.match(name.lower()):
            continue  # a standard pretrained YOLO downloaded as a helper, not one of your detectors
        full = os.path.normcase(os.path.abspath(os.path.join(models_dir, name)))
        if full in used:
            continue
        if min_age:
            try:
                if time.time() - os.path.getmtime(full) < min_age:
                    continue
            except OSError:
                continue
        key = slugify(os.path.splitext(name)[0])
        if key in keys:
            continue
        keys.add(key)
        found.append({
            "key": key,
            "name": os.path.splitext(name)[0].replace("_", " ").replace("-", " ").title(),
            "type": "model",
            "removable": True,
            "weights": os.path.join("models", name),
            "color": PALETTE[(len(module_cfgs) + len(found)) % len(PALETTE)],
        })
    return found


class StateStore:
    """Small JSON file holding whatever was changed from the dashboard."""

    def __init__(self, data_dir: str):
        os.makedirs(data_dir, exist_ok=True)
        self.path = os.path.join(data_dir, "state.json")
        self._lock = threading.Lock()
        self.data = {"version": 2, "camera": {}, "modules": {}}
        if os.path.isfile(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                self.data["camera"] = loaded.get("camera") or {}
                self.data["modules"] = loaded.get("modules") or {}
                if loaded.get("version", 1) < 2:
                    # The danger zone changed to tracking + a stay timer: drop the tuning saved for
                    # the old logic so the new defaults apply. The drawn zone is kept.
                    for old in ("conf", "min_frames", "alert_classes"):
                        (self.data["modules"].get("danger_zone") or {}).pop(old, None)
            except (OSError, ValueError):
                pass

    def module(self, key: str) -> dict:
        return dict(self.data["modules"].get(key) or {})

    def save_module(self, key: str, settings: dict):
        with self._lock:
            self.data["modules"][key] = settings
            self._write()

    def forget_module(self, key: str):
        with self._lock:
            if self.data["modules"].pop(key, None) is not None:
                self._write()

    def save_camera(self, source):
        with self._lock:
            self.data["camera"]["source"] = source
            self._write()

    def _write(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2)
        os.replace(tmp, self.path)
