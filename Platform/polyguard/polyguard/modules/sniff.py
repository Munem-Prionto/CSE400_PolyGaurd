"""Look inside a .pt file WITHOUT loading it, to decide how it must be opened.

A .pt file is a zip archive with a pickle inside. Reading the pickle's list of
referenced classes (never executing it) is enough to tell the formats apart:

  ultralytics   an Ultralytics YOLO checkpoint
  torchscript   a model exported with torch.jit.save(...)  (carries its own architecture)
  state_dict    weights only: torch.save(model.state_dict(), ...)
  model_pickle  a whole model object: torch.save(model, ...)
  yolov5        a checkpoint from the original YOLOv5 repository
  unknown       not a PyTorch file
"""
from __future__ import annotations

import json
import pickletools
import zipfile

ULTRALYTICS, TORCHSCRIPT, STATE_DICT, MODEL_PICKLE, YOLOV5, UNKNOWN = (
    "ultralytics", "torchscript", "state_dict", "model_pickle", "yolov5", "unknown")

# Classes a plain weights file may reference.
_WEIGHT_MODULES = ("collections", "torch._utils", "torch.serialization", "numpy", "torch._tensor", "torch.nn.parameter")


def _globals_of(pickle_bytes: bytes) -> set:
    """(module, name) pairs a pickle refers to. Parses opcodes only; runs nothing."""
    found, strings = set(), []
    try:
        for op, arg, _pos in pickletools.genops(pickle_bytes):
            if op.name == "GLOBAL" and isinstance(arg, str):
                mod, _, name = arg.partition(" ")
                found.add((mod, name))
            elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                strings.append(arg)
            elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
                found.add((strings[-2], strings[-1]))
    except Exception:
        pass
    return found


def sniff(path: str) -> dict:
    """Returns {"kind": ..., "classes": [...]} describing the file."""
    info = {"kind": UNKNOWN, "classes": []}
    try:
        if not zipfile.is_zipfile(path):
            return info
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if any(n.endswith("/constants.pkl") or "/code/" in n for n in names):
                info["kind"] = TORCHSCRIPT
                cfg = next((n for n in names if n.endswith("extra/config.txt")), None)
                if cfg:   # a YOLO model exported by Ultralytics says what it is and which classes it has
                    try:
                        data = json.loads(z.read(cfg).decode("utf-8", "ignore"))
                        if isinstance(data, dict) and data.get("names"):
                            info["ultralytics_export"] = {"task": str(data.get("task", "detect")), "imgsz": data.get("imgsz")}
                            if str(data.get("task")) == "pose":
                                info["task"] = "pose"
                    except Exception:
                        pass
                return info
            pkl = next((n for n in names if n.endswith("data.pkl")), None)
            if pkl is None:
                return info
            refs = _globals_of(z.read(pkl))
    except Exception:
        return info

    mods = {m for m, _ in refs}
    if any(m.startswith("ultralytics") for m in mods):
        info["kind"] = ULTRALYTICS
        if any(n.startswith("Pose") for _m, n in refs):
            info["task"] = "pose"   # people with body key-points (head, shoulders, hips, knees...)
    elif any(m == "models" or m.startswith("models.") for m in mods):
        info["kind"] = YOLOV5
    else:
        extra = sorted(f"{m}.{n}" for m, n in refs
                       if not (m == "torch" or any(m == w or m.startswith(w + ".") for w in _WEIGHT_MODULES)))
        info["kind"] = MODEL_PICKLE if extra else STATE_DICT
        info["classes"] = extra
    return info
