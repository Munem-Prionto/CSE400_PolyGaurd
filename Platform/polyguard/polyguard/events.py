"""Event manager: classifies, timestamps and stores every alert with a snapshot.

Everything stays on this computer: snapshots in data/snapshots/, the log in
data/events.jsonl (one JSON object per line - easy to load into pandas for the
evaluation chapter).
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2


class EventManager:
    def __init__(self, data_dir: str, keep: int = 300):
        self.data_dir = data_dir
        self.snap_dir = os.path.join(data_dir, "snapshots")
        self.log_path = os.path.join(data_dir, "events.jsonl")
        os.makedirs(self.snap_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._events = deque(maxlen=keep)
        self._next_id = 1
        self._load()

    def _load(self):
        if not os.path.isfile(self.log_path):
            return
        try:
            with open(self.log_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    self._events.append(ev)
                    self._next_id = max(self._next_id, int(ev.get("id", 0)) + 1)
        except OSError:
            pass

    def add(self, module, label: str, conf: float, image=None, source: str = "") -> dict:
        now = time.time()
        stamp = datetime.fromtimestamp(now)
        with self._lock:
            event_id = self._next_id
            self._next_id += 1
        snapshot = ""
        if image is not None:
            snapshot = f"{stamp.strftime('%Y%m%d_%H%M%S')}_{module.key}_{event_id}.jpg"
            try:
                cv2.imwrite(os.path.join(self.snap_dir, snapshot), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            except Exception:
                snapshot = ""
        event = {
            "id": event_id,
            "ts": round(now, 3),
            "time": stamp.strftime("%Y-%m-%d %H:%M:%S"),
            "module": module.key,
            "module_name": module.name,
            "color": module.color,
            "label": label,
            "conf": round(float(conf), 3),
            "snapshot": snapshot,
            "camera": source,
        }
        with self._lock:
            self._events.append(event)
            try:
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event) + "\n")
            except OSError:
                pass
        return event

    def list(self, after: int = 0, limit: int = 60) -> list:
        with self._lock:
            items = [e for e in self._events if e["id"] > after]
        return items[-limit:]

    def clear(self):
        """Empty the dashboard list and the log. Snapshot images are deleted too."""
        with self._lock:
            self._events.clear()
            try:
                open(self.log_path, "w").close()
            except OSError:
                pass
            for name in os.listdir(self.snap_dir):
                if name.lower().endswith(".jpg"):
                    try:
                        os.remove(os.path.join(self.snap_dir, name))
                    except OSError:
                        pass
