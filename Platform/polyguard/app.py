"""PolyGuard - start with:  python app.py   then open http://127.0.0.1:8000"""
from __future__ import annotations

import os
import shutil
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from polyguard.camera import Camera
from polyguard.events import EventManager
from polyguard.pipeline import Pipeline
from polyguard.store import PALETTE, StateStore, load_config, slugify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(MODELS_DIR, exist_ok=True)

cfg = load_config(BASE_DIR)
store = StateStore(DATA_DIR)
events = EventManager(DATA_DIR)
camera = Camera(
    source=store.data["camera"].get("source", cfg["camera"]["source"]),
    loop_file=bool(cfg["camera"].get("loop_file", True)),
    max_width=int(cfg["camera"].get("max_width", 1280) or 0),
)
pipeline = Pipeline(BASE_DIR, cfg, camera, events, store)
shutting_down = threading.Event()


@asynccontextmanager
async def lifespan(_app):
    camera.start()
    pipeline.start()
    yield
    shutting_down.set()
    pipeline.stop()
    camera.stop()


app = FastAPI(title="PolyGuard", lifespan=lifespan)
app.mount("/snapshots", StaticFiles(directory=events.snap_dir), name="snapshots")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ModulePatch(BaseModel):
    name: Optional[str] = None
    enabled: Optional[bool] = None
    conf: Optional[float] = None
    cooldown: Optional[float] = None
    min_frames: Optional[int] = None
    crop_to_zone: Optional[bool] = None
    alert_classes: Optional[List[str]] = None
    zone: Optional[List[List[float]]] = None
    custom_names: Optional[List[str]] = None
    imgsz: Optional[int] = None
    dwell_seconds: Optional[float] = None
    anchor: Optional[str] = None
    rule: Optional[str] = None
    rule_seconds: Optional[float] = None
    rule_count: Optional[int] = None


class CameraPatch(BaseModel):
    source: str


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"), headers={"Cache-Control": "no-store"})


@app.get("/video")
def video():
    """Live annotated video as an MJPEG stream (works in a plain <img> tag)."""
    delay = 1.0 / max(1, int(cfg["stream"].get("fps", 15)))

    def frames():
        while not shutting_down.is_set():
            started = time.time()
            jpeg = pipeline.render_jpeg()
            if jpeg:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(max(0.0, delay - (time.time() - started)))

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/state")
def get_state():
    return pipeline.state()


@app.post("/api/modules/{key}")
def patch_module(key: str, patch: ModulePatch):
    try:
        module = pipeline.update_module(key, patch.model_dump(exclude_unset=True))
    except KeyError:
        raise HTTPException(404, "Unknown module")
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc))
    return module.to_dict()


def _save_upload(file: UploadFile, target: str):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".part"
    with open(tmp, "wb") as out:
        shutil.copyfileobj(file.file, out)
    os.replace(tmp, target)


@app.post("/api/upload")
def upload_model(file: UploadFile = File(...), key: str = Form(""), name: str = Form("")):
    """Add a model: into an existing detector (key) or as a brand new one.

    A .txt file with the same name as a model (one class name per line) is
    accepted too and becomes that model's class names.
    """
    filename = os.path.basename(file.filename or "")
    stem, ext = os.path.splitext(filename)
    ext = ext.lower()

    if ext == ".txt":
        owner = pipeline.get(key) if key else pipeline.get(slugify(stem))
        if owner is None:
            raise HTTPException(400, f"No detector matches '{filename}'. Add the .pt file first, then its .txt.")
        raw = file.file.read(20000).decode("utf-8", "ignore")
        names = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        pipeline.update_module(owner.key, {"custom_names": names})
        return owner.to_dict()
    if ext not in (".pt", ".pth"):
        raise HTTPException(400, "Please choose a .pt model file")

    module = pipeline.get(key) if key else None
    if key and module is None:
        raise HTTPException(404, "Unknown module")

    with pipeline._scan_lock:  # keep the folder scanner away while the file is being written
        if module is not None:
            target = module.resolve(module.weights) or os.path.join(MODELS_DIR, f"{module.key}.pt")
            _save_upload(file, target)
            # a different model: forget the old model's class names and choices, they would not fit
            sidecar = os.path.splitext(target)[0] + ".txt"
            if os.path.exists(sidecar):
                os.makedirs(os.path.join(MODELS_DIR, "_removed"), exist_ok=True)
                os.replace(sidecar, os.path.join(MODELS_DIR, "_removed", os.path.basename(sidecar) + ".old"))
            module.custom_names = None
            module.alert_classes = None
            pipeline.weights_replaced(module)
            store.save_module(module.key, module.settings())
            return module.to_dict()

        # A file named after a detector (fire.pt, package.pt, violence.pt, shoplifting.pt...) goes into
        # that detector: it fills an empty slot or replaces the model already there (no duplicate card).
        slot = None
        if not name.strip():
            slug = slugify(stem)
            slot = pipeline.get(slug) or next((m for m in pipeline.modules if slug in (m.aliases or [])), None)
        if slot is not None and slot.type_name != "zone":
            rel = slot.weights or os.path.join("models", f"{slot.key}.pt")
            for alt in slot.alias_paths():   # a newer upload wins: put the old alias file away
                if os.path.isfile(alt):
                    os.makedirs(os.path.join(MODELS_DIR, "_removed"), exist_ok=True)
                    os.replace(alt, os.path.join(MODELS_DIR, "_removed", os.path.basename(alt) + ".old"))
            target = rel if os.path.isabs(rel) else os.path.join(BASE_DIR, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            replacing = os.path.isfile(target)
            _save_upload(file, target)
            if replacing:  # a different model: the old model's class names and choices would not fit
                sidecar = os.path.splitext(target)[0] + ".txt"
                if os.path.exists(sidecar):
                    os.makedirs(os.path.join(MODELS_DIR, "_removed"), exist_ok=True)
                    os.replace(sidecar, os.path.join(MODELS_DIR, "_removed", os.path.basename(sidecar) + ".old"))
                slot.custom_names = None
                slot.alert_classes = None
            pipeline.weights_replaced(slot)
            pipeline.switch_on(slot)
            store.save_module(slot.key, slot.settings())
            return slot.to_dict()

        label = name.strip() or stem.replace("_", " ").replace("-", " ").title()
        new_key = slugify(label)
        taken = {m.key for m in pipeline.modules}
        base, n = new_key, 2
        while new_key in taken or os.path.exists(os.path.join(MODELS_DIR, f"{new_key}.pt")):
            new_key, n = f"{base}_{n}", n + 1
        _save_upload(file, os.path.join(MODELS_DIR, f"{new_key}.pt"))
        module = pipeline.add_module({
            "key": new_key,
            "name": label[:60],
            "type": "model",
            "removable": True,
            "weights": os.path.join("models", f"{new_key}.pt"),
            "color": PALETTE[len(pipeline.modules) % len(PALETTE)],
        })
    pipeline.switch_on(module)
    store.save_module(module.key, module.settings())
    return module.to_dict()


@app.delete("/api/modules/{key}")
def delete_module(key: str):
    try:
        pipeline.remove_module(key)
    except KeyError:
        raise HTTPException(404, "Unknown module")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True}


VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv")


@app.post("/api/video")
def upload_video(file: UploadFile = File(...)):
    """Use a video file as the camera: saved into data/videos and played in a loop."""
    filename = os.path.basename(file.filename or "")
    stem, ext = os.path.splitext(filename)
    if ext.lower() not in VIDEO_EXT:
        raise HTTPException(400, "Please choose a video file (" + ", ".join(VIDEO_EXT) + ")")
    target = os.path.join(DATA_DIR, "videos", slugify(stem) + ext.lower())
    _save_upload(file, target)
    camera.set_source(target)
    store.save_camera(target)
    return camera.status()


@app.post("/api/camera")
def set_camera(patch: CameraPatch):
    source = patch.source.strip()
    if not source:
        raise HTTPException(400, "Enter a camera address, a webcam number or a video file path")
    if "***" in source:  # the masked address was sent back unchanged: just reconnect
        camera.set_source(camera.source)
    else:
        camera.set_source(source)
        store.save_camera(source)
    return camera.status()


@app.get("/api/events")
def get_events(after: int = 0):
    return events.list(after=after)


@app.delete("/api/events")
def clear_events():
    events.clear()
    return {"ok": True}


def main():
    host = str(cfg["server"].get("host", "127.0.0.1"))
    port = int(cfg["server"].get("port", 8000))
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}"
    print("\n  PolyGuard is running")
    print(f"  Dashboard : {url}")
    print(f"  Camera    : {camera.status()['source']}")
    print("  Stop      : Ctrl+C\n")
    if cfg["server"].get("open_browser", True):
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=1)


if __name__ == "__main__":
    main()
