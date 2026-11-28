"""The one module type that runs a neural network from a .pt file.

It does not care which kind of model the file holds: `open_model()` works that
out and hands back a back-end. This class adds everything that is the same for
all models: class names, which classes raise an alert, zones, and results.
"""
from __future__ import annotations

import json
import os
import re
import time

import cv2
import numpy as np

from .backends import ModelError, open_model
from .base import ERROR, LOADING, READY, Detection, DetectionModule, ModuleResult

_NEGATIVE = re.compile(r"^(no|non|not|none|normal|safe|neutral|background|negative|calm|clear|empty|nothing|ok|peaceful)([\s_\-]|$)")
_NEGATIVE_GLUED = re.compile(r"^(non|no)(fire|smoke|violen|fight|package|parcel|person|danger)")


def looks_negative(name: str) -> bool:
    """'NonViolence', 'no_fire', 'normal'... are classes that must NOT raise an alert."""
    n = name.lower().strip()
    return bool(_NEGATIVE.match(n) or _NEGATIVE_GLUED.match(n))


def short_name(module_name: str) -> str:
    n = re.sub(r"\b(detection|detector|detect|model|classifier|classification)\b", "", module_name.lower())
    return re.sub(r"\s+", " ", n).strip() or "object"


def default_names(module_name: str, task: str, n: int) -> list:
    """Best guess when the file does not carry class names."""
    thing = short_name(module_name)
    if task == "detect":
        return [thing] if n <= 1 else [f"class {i + 1}" for i in range(n)]
    if n <= 1:
        return [thing]
    if n == 2:
        return ["normal", thing]  # the usual convention: index 1 is the thing being looked for
    return [f"class {i}" for i in range(n)]


_NOT_THE_THING = {"hydrant", "extinguisher", "truck", "alarm", "engine", "station"}


def _prefer_match(name, prefers):
    """True if a class name is one of the wanted words ('fire', 'smoke'...) - 'fire hydrant' is not."""
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w]
    if any(w in _NOT_THE_THING for w in words):
        return False
    return any(w == p or w.endswith(p) for w in words for p in prefers)


class ModelModule(DetectionModule):
    type_name = "model"
    anchor = "center"   # which point of a box must be inside the zone

    EDITABLE = DetectionModule.EDITABLE + ("custom_names", "imgsz", "rule", "rule_seconds", "rule_count")

    def __init__(self, cfg, base_dir, inference=None):
        super().__init__(cfg, base_dir, inference)
        # WHEN to alert: "seen" = as soon as a chosen class is seen; "stays" = it must stay in view for
        # rule_seconds; "count" = at least rule_count of them at the same time
        self.rule = str(cfg.get("rule", "seen")) if str(cfg.get("rule", "seen")) in ("seen", "stays", "count") else "seen"
        self.rule_seconds = float(cfg.get("rule_seconds", 5.0))
        self.rule_count = int(cfg.get("rule_count", 3))
        from .tracking import Tracker
        self._rule_tracker = Tracker()
        self._rule_since = {}
        self.watch_classes = [str(c) for c in (cfg.get("classes") or [])]
        self.anchor = cfg.get("anchor", self.anchor)
        self.names_cfg = [str(n) for n in (cfg.get("class_names") or [])]
        self.prefer_classes = [str(n).lower() for n in (cfg.get("prefer_classes") or [])]
        self.custom_names = cfg.get("custom_names") or None   # set from the dashboard
        self.mean = tuple(cfg.get("mean", (0.485, 0.456, 0.406)))
        self.std = tuple(cfg.get("std", (0.229, 0.224, 0.225)))
        self.removable = bool(cfg.get("removable", False))
        self.backend = None
        self.kind = ""
        self.names_guessed = False
        self._auto_alert: list = []

    # ------------------------------------------------------------- arch cache
    def _cache_path(self):
        return os.path.join(self.base_dir, "data", "model_cache.json")

    def _cache_key(self, path):
        try:
            return f"{os.path.basename(path)}:{os.path.getsize(path)}"
        except OSError:
            return ""

    def _cached_arch(self, path):
        try:
            with open(self._cache_path(), "r", encoding="utf-8") as fh:
                return json.load(fh).get(self._cache_key(path))
        except (OSError, ValueError):
            return None

    def _remember_arch(self, path, arch):
        if not arch:
            return
        try:
            data = {}
            if os.path.isfile(self._cache_path()):
                with open(self._cache_path(), "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            data[self._cache_key(path)] = arch
            os.makedirs(os.path.dirname(self._cache_path()), exist_ok=True)
            with open(self._cache_path(), "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=1)
        except (OSError, ValueError):
            pass

    # ------------------------------------------------------------------ names
    def _sidecar_names(self, path):
        """Optional text file next to the model: same name, .txt, one class per line."""
        txt = os.path.splitext(path)[0] + ".txt"
        try:
            with open(txt, "r", encoding="utf-8") as fh:
                names = [ln.strip() for ln in fh if ln.strip()]
            return names or None
        except OSError:
            return None

    def apply_names(self):
        b = self.backend
        if b is None:
            return
        if b.names_editable:
            given = self.custom_names or self.names_cfg or self._sidecar_names(self.weights_path())
            self.names_guessed = not given and (b.task == "classify" and b.n_classes != 1 or b.n_classes > 1)
            names = list(given or [])
            if b.n_classes:  # make the list exactly as long as the model's outputs
                fallback = default_names(self.name, b.task, b.n_classes)
                names = (names + fallback[len(names):])[:b.n_classes]
            elif not names:
                names = default_names(self.name, b.task, 1)
            b.names = names
        names = list(b.names)
        if self.watch_classes:
            wanted = {w.lower() for w in self.watch_classes}
            kept = [n for n in names if n.lower() in wanted]
            names = kept or names
        self.class_names = names
        auto = [n for n in names if not looks_negative(n)]
        if self.prefer_classes:  # e.g. a fire model that also knows "smoke": start with fire only
            wanted = [n for n in auto if _prefer_match(n, self.prefer_classes)]
            # names that were only guessed ("class 1"...) say nothing, so only real names can prove a wrong model
            self.no_prefer_match = not wanted and not self.names_guessed
            if self.no_prefer_match:
                auto = ["\u0000none"]   # a general model: alert on nothing rather than on random classes
            else:
                auto = wanted or auto
        else:
            self.no_prefer_match = False
        self._auto_alert = auto or list(names)
        if self.alert_classes is not None:
            kept = [c for c in self.alert_classes if c in names]
            self.alert_classes = kept or None

    def set_custom_names(self, names):
        cleaned = [str(n).strip()[:40] for n in (names or []) if str(n).strip()]
        self.custom_names = cleaned or None
        self.alert_classes = None  # names changed: go back to the automatic choice
        self.apply_names()
        self.reset_runtime()

    def set_imgsz(self, imgsz):
        self.imgsz = min(max(int(imgsz or 0), 0), 1920)
        if self.backend is not None:
            self.backend.set_imgsz(self.imgsz)

    def effective_alert_classes(self):
        return list(self.alert_classes) if self.alert_classes is not None else list(self._auto_alert)

    # ------------------------------------------------------------------- load
    def load(self):
        self.status = LOADING
        self.error = ""
        try:
            path = self.weights_path()
            if not path:
                raise ModelError("model file not found")
            if not os.path.isfile(path):
                # Only the standard fallback model can be missing: Ultralytics downloads it once.
                from .backends import UltralyticsBackend
                try:
                    backend = UltralyticsBackend(path, self.device, self.imgsz, self.watch_classes)
                except ModelError:
                    raise
                except Exception as exc:
                    raise ModelError(f"could not download {os.path.basename(path)} (internet is needed the "
                                     f"first time): {str(exc)[:160]}") from exc
            else:
                backend = open_model(path, device=self.device, imgsz=self.imgsz, watch=self.watch_classes,
                                     prefer_arch=self._cached_arch(path), mean=self.mean, std=self.std)
            self.backend = backend
            self.task = backend.task
            self.kind = backend.kind
            self._remember_arch(path, backend.arch)
            self.apply_names()
            self.reset_runtime()
            self.status = READY
        except Exception as exc:
            self.backend = None
            self.status = ERROR
            text = str(exc).strip() or type(exc).__name__
            self.error = "Could not load model: " + text[:400]

    def unload(self):
        self.backend = None
        self.kind = ""
        super().unload()

    def hint(self):
        base = super().hint()
        if base:
            return base
        if self.status == READY and getattr(self, "no_prefer_match", False) and self.alert_classes is None:
            return (f"This file has {len(self.class_names)} general classes (person, car, ...) and none of them is "
                    f"{' / '.join(self.prefer_classes)}. It is not a trained model for this job: upload the right .pt")
        if self.status == READY and self.names_guessed:
            return "Class names are a guess: check them under Advanced"
        return ""

    def to_dict(self):
        d = super().to_dict()
        d.update({"rule": self.rule, "rule_seconds": self.rule_seconds, "rule_count": self.rule_count})
        b = self.backend
        d.update({
            "kind": self.kind,
            "names_editable": bool(b and b.names_editable),
            "names_guessed": bool(self.names_guessed and b),
            "imgsz": self.imgsz,
            "removable": self.removable,
        })
        return d

    # ------------------------------------------------------------------ infer
    def _zone_polygon(self, w, h):
        if len(self.zone) < 3:
            return None
        return np.array([[p[0] * w, p[1] * h] for p in self.zone], dtype=np.int32)

    def crop_for_zone(self, frame, poly):
        """Optionally cut the frame down to the zone's bounding box. Returns (image, x_offset, y_offset)."""
        h, w = frame.shape[:2]
        if poly is not None and self.crop_to_zone:
            x, y, bw, bh = cv2.boundingRect(poly)
            pad = int(0.05 * max(bw, bh))
            x0, y0 = max(x - pad, 0), max(y - pad, 0)
            x1, y1 = min(x + bw + pad, w), min(y + bh + pad, h)
            if x1 - x0 > 16 and y1 - y0 > 16:
                return frame[y0:y1, x0:x1], x0, y0
        return frame, 0, 0

    def classification_result(self, label, conf, poly, alert_set):
        result = ModuleResult()
        result.top_label, result.top_conf = label, float(conf)
        result.alert = label in alert_set and conf >= self.conf
        if self.require_zone and poly is None:
            result.alert = False
        result.banner = f"{label} {conf * 100:.0f}%"
        if label == "collecting frames":   # a clip model that has not yet seen enough video
            result.banner, result.alert = "collecting frames...", False
        self.count = 1 if result.alert else 0
        return result

    def _apply_rule(self, result):
        """Turn 'a chosen class is visible' into the alert rule the user picked on the card."""
        eligible = [d for d in result.detections if d.alert]
        if self.rule == "stays":
            now = time.time()
            self._rule_tracker.forget_after = max(1.0, 3.0 * self.infer_ms / 1000.0 + 0.5)
            ids = self._rule_tracker.update([d.box for d in eligible], now)
            for d, tid in zip(eligible, ids):
                held = now - self._rule_since.setdefault(tid, now)
                done = held >= self.rule_seconds
                d.alert, d.tone = done, "alert" if done else "warn"
                d.text = f"{d.label} {held:.0f}s" + (" ALERT" if done else "")
            for tid in [t for t in self._rule_since if t not in self._rule_tracker.tracks]:
                del self._rule_since[tid]
        elif self.rule == "count":
            enough = len(eligible) >= self.rule_count
            for d in eligible:
                d.alert, d.tone = enough, "alert" if enough else "warn"
                d.text = f"{d.label} ({len(eligible)}/{self.rule_count})"

    def reset_runtime(self):
        super().reset_runtime()
        if getattr(self, "backend", None) is not None and hasattr(self.backend, "reset"):
            self.backend.reset()   # a clip model starts collecting frames again
        if hasattr(self, "_rule_tracker"):
            self._rule_tracker.reset()
            self._rule_since.clear()

    def detection_result(self, rows, poly, alert_set):
        """rows = [(x1, y1, x2, y2, conf, label), ...] in full-frame pixels."""
        result = ModuleResult()
        shown = set(self.class_names)
        for x1, y1, x2, y2, c, label in rows:
            if self.watch_classes and label not in shown:
                continue
            if label not in alert_set and not self.require_zone:
                continue  # a class the user switched off: do not show it at all
            inside = True
            if poly is not None:
                ax = (x1 + x2) / 2.0
                ay = y2 if self.anchor == "bottom" else (y1 + y2) / 2.0
                inside = cv2.pointPolygonTest(poly, (float(ax), float(ay)), False) >= 0
            armed = not (self.require_zone and poly is None)
            is_alert = inside and armed and label in alert_set
            if poly is not None and not inside and not self.require_zone:
                continue  # outside the region of interest: ignore completely
            result.detections.append(Detection((x1, y1, x2, y2), label, float(c), is_alert, inside))
        self._apply_rule(result)
        hits = [d for d in result.detections if d.alert]
        if hits:
            best = max(hits, key=lambda d: d.conf)
            result.alert, result.top_label, result.top_conf = True, best.label, best.conf
        self.count = len(hits)
        return result

    def infer(self, frame) -> ModuleResult:
        backend = self.backend
        h, w = frame.shape[:2]
        poly = self._zone_polygon(w, h)
        alert_set = set(self.effective_alert_classes())
        img, ox, oy = self.crop_for_zone(frame, poly)

        started = time.perf_counter()
        out = backend.predict(img, self.conf)
        if backend.task == "classify":
            result = self.classification_result(out[0], out[1], poly, alert_set)
        else:
            rows = [(x1 + ox, y1 + oy, x2 + ox, y2 + oy, c, label) for x1, y1, x2, y2, c, label in out]
            result = self.detection_result(rows, poly, alert_set)
        self.infer_ms = (time.perf_counter() - started) * 1000.0
        return result
