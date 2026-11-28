"""The unified pipeline: one camera in, any number of switchable modules on top.

Camera thread  -> always holds the newest frame
Inference loop -> runs ONLY the modules that are switched on, on that frame
Stream         -> newest frame + newest results, encoded as MJPEG for the dashboard

Switched-off modules cost nothing: their model is not loaded and never runs.
"""
from __future__ import annotations

import os
import shutil
import threading
import time

import cv2

from .draw import annotate, placeholder
from .modules import build_module
from .modules.base import ERROR, IDLE, LOADING, MISSING, READY
from .store import discover_modules

RESULT_TTL = 2.0  # seconds a result stays on screen if no newer one arrives


class Pipeline:
    def __init__(self, base_dir, cfg, camera, events, store):
        self.base_dir = base_dir
        self.cfg = cfg
        self.camera = camera
        self.events = events
        self.store = store
        self.jpeg_quality = int(cfg["stream"].get("jpeg_quality", 78))

        self.modules = []
        for mcfg in list(cfg["modules"]) + discover_modules(base_dir, cfg["modules"]):
            self._create(mcfg)

        self._results = {}
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._jpeg_key = None
        self._jpeg = b""
        self._version = 0
        self._stop = threading.Event()
        self._thread = None
        self._last_scan = time.time()
        self._scan_lock = threading.Lock()
        self.fps = 0.0

    # -------------------------------------------------------------- modules
    def _create(self, mcfg: dict):
        merged = dict(mcfg)
        merged.update(self.store.module(mcfg["key"]))  # dashboard settings win
        module = build_module(merged, self.base_dir, self.cfg["inference"])
        module.refresh_availability()
        self.modules.append(module)
        return module

    def get(self, key: str):
        for m in self.modules:
            if m.key == key:
                return m
        return None

    def add_module(self, mcfg: dict):
        return self._create(mcfg)

    def rescan(self, min_age: float = 2.0):
        """Pick up .pt files that were copied into models/ while PolyGuard is running."""
        with self._scan_lock:
            known = [{"key": m.key, "weights": m.weights, "fallback_weights": m.fallback_weights,
                      "alias_paths": m.alias_paths()} for m in self.modules]
            added = []
            for mcfg in discover_modules(self.base_dir, known, min_age=min_age):
                m = self._create(mcfg)
                added.append(m)
                self.switch_on(m)  # a model dropped in while running starts working by itself
            return added

    def switch_on(self, module):
        """Turn a freshly added model on (detectors that need a drawn zone are left alone)."""
        if getattr(module, "require_zone", False) or module.type_name == "zone":
            return
        try:
            self.update_module(module.key, {"enabled": True})
        except Exception:
            pass

    def remove_module(self, key: str):
        """Take a detector out of PolyGuard. Its file is moved to models/_removed, not deleted."""
        m = self.get(key)
        if m is None:
            raise KeyError(key)
        if not getattr(m, "removable", False):
            raise ValueError("Built-in detectors cannot be removed. Switch it off instead.")
        m.enabled = False
        self.modules = [x for x in self.modules if x is not m]
        with self._lock:
            self._results.pop(key, None)
            self._version += 1
        path = m.resolve(m.weights)
        m.unload()
        if path and os.path.isfile(path):
            bin_dir = os.path.join(os.path.dirname(path), "_removed")
            os.makedirs(bin_dir, exist_ok=True)
            target = os.path.join(bin_dir, os.path.basename(path))
            if os.path.exists(target):
                target = os.path.join(bin_dir, f"{int(time.time())}_{os.path.basename(path)}")
            shutil.move(path, target)
        self.store.forget_module(key)

    def _load_async(self, module):
        if module.status in (LOADING, READY):
            return
        module.status = LOADING
        threading.Thread(target=module.load, name=f"load-{module.key}", daemon=True).start()

    def update_module(self, key: str, patch: dict):
        m = self.get(key)
        if m is None:
            raise KeyError(key)
        if "name" in patch and str(patch["name"]).strip():
            m.name = str(patch["name"]).strip()[:60]
        if "conf" in patch:
            m.conf = min(max(float(patch["conf"]), 0.05), 0.99)
        if "cooldown" in patch:
            m.cooldown = min(max(float(patch["cooldown"]), 0.0), 3600.0)
        if "min_frames" in patch:
            m.min_frames = min(max(int(patch["min_frames"]), 1), 60)
        if "crop_to_zone" in patch:
            m.crop_to_zone = bool(patch["crop_to_zone"])
        if "custom_names" in patch and hasattr(m, "set_custom_names"):
            m.set_custom_names(patch["custom_names"])
        if "imgsz" in patch and hasattr(m, "set_imgsz"):
            m.set_imgsz(patch["imgsz"] or 0)
        if "rule" in patch and hasattr(m, "rule"):
            if str(patch["rule"]) not in ("seen", "stays", "count"):
                raise ValueError("rule must be seen, stays or count")
            m.rule = str(patch["rule"])
            m.reset_runtime()
        if "rule_seconds" in patch and hasattr(m, "rule_seconds"):
            m.rule_seconds = min(max(float(patch["rule_seconds"]), 0.5), 3600.0)
        if "rule_count" in patch and hasattr(m, "rule_count"):
            m.rule_count = min(max(int(patch["rule_count"]), 1), 1000)
        if "dwell_seconds" in patch and hasattr(m, "dwell_seconds"):
            m.dwell_seconds = min(max(float(patch["dwell_seconds"]), 0.0), 600.0)
        if "anchor" in patch and hasattr(m, "tracker"):
            m.anchor = "bottom" if str(patch["anchor"]) == "bottom" else "center"
            m.reset_runtime()
        if "alert_classes" in patch:
            classes = patch["alert_classes"]
            m.alert_classes = None if classes is None else [str(c) for c in classes]
        if "zone" in patch:
            pts = patch["zone"] or []
            if pts and len(pts) < 3:
                raise ValueError("A zone needs at least 3 points")
            m.zone = [[min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0)] for x, y in pts]
            m.reset_runtime()
        if "enabled" in patch:
            want = bool(patch["enabled"])
            m.refresh_availability()
            if want and m.status == MISSING:
                raise ValueError(m.hint())
            m.enabled = want
            if want:
                if m.status in (IDLE, ERROR):
                    self._load_async(m)
            else:
                m.reset_runtime()
                with self._lock:
                    self._results.pop(m.key, None)
        self._version += 1
        self.store.save_module(m.key, m.settings())
        return m

    def weights_replaced(self, module):
        """Call after a new .pt was saved for this module."""
        was_enabled = module.enabled
        module.unload()
        module.enabled = was_enabled and module.status != MISSING
        if module.enabled:
            self._load_async(module)
        self._version += 1

    # ------------------------------------------------------------ lifecycle
    def start(self):
        for m in self.modules:
            if m.enabled:
                self._load_async(m)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="inference", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    # ------------------------------------------------------ inference threads
    def _loop(self):
        """Supervisor: every switched-on, loaded module gets its own worker thread.

        Modules run side by side, so a heavy detector that needs a second per
        frame does not slow down a light one that needs 20 ms.
        """
        workers = {}
        while not self._stop.is_set():
            active = 0
            for m in list(self.modules):
                if m.enabled and m.status == READY:
                    active += 1
                    t = workers.get(m.key)
                    if t is None or not t.is_alive():
                        t = threading.Thread(target=self._work, args=(m,), name=f"infer-{m.key}", daemon=True)
                        workers[m.key] = t
                        t.start()
            rates = [m.rate for m in self.modules if m.enabled and m.status == READY and getattr(m, "rate", 0)]
            self.fps = max(rates) if rates else 0.0
            time.sleep(0.1)

    def _work(self, m):
        last_id = -1
        last_tick = time.time()
        m.rate = 0.0
        while not self._stop.is_set() and m.enabled and m.status == READY and m in self.modules:
            frame, frame_id = self.camera.read()
            if frame is None or frame_id == last_id:
                time.sleep(0.005)
                continue
            last_id = frame_id
            try:
                res = m.infer(frame)
            except Exception as exc:
                m.status = ERROR
                m.error = f"Inference failed: {str(exc)[:300]}"
                m.reset_runtime()
                break
            if not m.enabled:  # switched off while it was running
                break
            fired = m.register(res.alert, time.time())
            with self._lock:
                self._results[m.key] = res
                self._version += 1
                snapshot_results = dict(self._results) if fired else None
            if fired:
                shot = annotate(frame.copy(), self.modules, snapshot_results)
                self.events.add(m, res.top_label, res.top_conf, shot, self.camera.status()["source"])
            now = time.time()
            dt, last_tick = now - last_tick, now
            if dt > 0:
                m.rate = 1.0 / dt if not m.rate else m.rate * 0.8 + 0.2 / dt
        m.rate = 0.0
        with self._lock:
            if not m.enabled or m.status != READY:
                self._results.pop(m.key, None)
            self._version += 1

    # --------------------------------------------------------------- output
    def render_jpeg(self) -> bytes:
        frame, frame_id = self.camera.read()
        with self._lock:
            now = time.time()
            slow = {m.key: m.infer_ms / 1000.0 for m in self.modules}   # slow models keep their boxes longer
            results = {k: r for k, r in self._results.items() if now - r.ts < RESULT_TTL + 2 * slow.get(k, 0)}
            version = self._version
        key = (frame_id, version, frame is None)
        with self._render_lock:
            if key == self._jpeg_key and self._jpeg:
                return self._jpeg
            if frame is None:
                img = placeholder(self.camera.error)
            else:
                img = annotate(frame.copy(), self.modules, results)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                self._jpeg_key, self._jpeg = key, buf.tobytes()
            return self._jpeg

    def state(self) -> dict:
        if time.time() - self._last_scan > 3.0:
            self._last_scan = time.time()
            try:
                self.rescan()
            except Exception:
                pass
        for m in self.modules:
            was_missing = m.status == MISSING
            m.refresh_availability()
            if was_missing and m.status != MISSING:
                self.switch_on(m)  # its .pt file just arrived
        return {
            "camera": self.camera.status(),
            "inference_fps": round(self.fps, 1),
            "modules": [m.to_dict() for m in self.modules],
        }
