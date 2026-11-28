"""Camera layer: one background thread that always holds the newest frame.

Works with anything OpenCV can open - an RTSP/HTTP stream from a CCTV or IP
camera, a USB webcam index, or a video file - so the rest of PolyGuard never
needs to know which brand of camera is on the other end.
"""
from __future__ import annotations

import os
import re
import threading
import time
import unicodedata

# RTSP over TCP is far more stable than UDP on home Wi-Fi (no grey smeared frames).
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402  (must come after the env var above)


def parse_source(source):
    """'0' -> 0 (webcam index); everything else stays a URL / file path."""
    if isinstance(source, int):
        return source
    # Paths copied from Windows dialogs can carry invisible direction marks and quotes.
    s = "".join(ch for ch in str(source) if unicodedata.category(ch) not in ("Cf", "Cc"))
    s = s.strip().strip('"').strip("'").strip()
    return int(s) if s.isdigit() else s


def mask_source(source) -> str:
    """Hide the password of rtsp://user:pass@host before showing it anywhere."""
    return re.sub(r"(://[^:/@\s]+):[^@\s]+@", r"\1:***@", str(source))


class Camera:
    RETRY_SECONDS = 3.0

    def __init__(self, source=0, loop_file: bool = True, max_width: int = 1280):
        self.source = parse_source(source)
        self.loop_file = loop_file
        self.max_width = int(max_width or 0)

        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._stop = threading.Event()
        self._reopen = threading.Event()
        self._thread = None

        self.connected = False
        self.error = "Starting"
        self.fps = 0.0
        self.size = (0, 0)

    # ------------------------------------------------------------------ API
    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def set_source(self, source):
        self.source = parse_source(source)
        self.error = "Connecting"
        self.connected = False   # shown as "Connecting" until the new source really delivers frames
        self._reopen.set()

    def read(self):
        """Newest frame and its id. Treat the frame as read-only (copy before drawing)."""
        with self._lock:
            return self._frame, self._frame_id

    def status(self) -> dict:
        return {
            "source": mask_source(self.source),
            "connected": self.connected,
            "error": "" if self.connected else self.error,
            "fps": round(self.fps, 1),
            "width": self.size[0],
            "height": self.size[1],
        }

    # ------------------------------------------------------------ internals
    def _is_file(self) -> bool:
        return isinstance(self.source, str) and os.path.isfile(self.source)

    def _open(self):
        src = self.source
        cap = None
        try:
            if isinstance(src, int):
                # DirectShow opens webcams much faster on Windows.
                cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(src)
                if not cap.isOpened() and os.name == "nt":
                    cap.release()
                    cap = cv2.VideoCapture(src)
            elif self._is_file():
                cap = cv2.VideoCapture(src)
            else:
                try:  # give up on a dead address after 8 s instead of hanging
                    cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000,
                    ])
                except Exception:
                    cap = cv2.VideoCapture(src)
        except Exception as exc:  # pragma: no cover - defensive
            self.error = f"Cannot open source: {exc}"
            return None
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return None
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _lost(self, message: str):
        self.connected = False
        self.error = message
        self.fps = 0.0
        with self._lock:
            self._frame = None
            self._frame_id += 1

    def _wait(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end and not self._stop.is_set() and not self._reopen.is_set():
            time.sleep(0.1)

    def _run(self):
        cap = None
        is_file = False
        frame_delay = 0.0
        last_tick = time.time()

        while not self._stop.is_set():
            if cap is None or self._reopen.is_set():
                if cap is not None:
                    cap.release()
                    cap = None
                self._reopen.clear()
                cap = self._open()
                if cap is None:
                    self._lost("Cannot open camera source - check the address, username and password")
                    self._wait(self.RETRY_SECONDS)
                    continue
                is_file = self._is_file()
                file_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                if not 1.0 <= file_fps <= 120.0:
                    file_fps = 25.0
                frame_delay = 1.0 / file_fps if is_file else 0.0
                last_tick = time.time()

            started = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_file and self.loop_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    self._lost("Video ended" if is_file else "Signal lost - reconnecting")
                    self._wait(self.RETRY_SECONDS)
                    continue

            h, w = frame.shape[:2]
            if self.max_width and w > self.max_width:
                scale = self.max_width / float(w)
                frame = cv2.resize(frame, (self.max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]

            with self._lock:
                self._frame = frame
                self._frame_id += 1
            self.size = (w, h)
            self.connected = True
            self.error = ""

            now = time.time()
            dt = now - last_tick
            last_tick = now
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else self.fps * 0.9 + inst * 0.1

            if frame_delay:  # play files at their real speed
                spare = frame_delay - (time.time() - started)
                if spare > 0:
                    time.sleep(spare)

        if cap is not None:
            cap.release()
