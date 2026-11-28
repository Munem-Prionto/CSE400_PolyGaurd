"""Model back-ends: one small adapter per way a .pt file can be opened.

Every back-end answers the same two questions, so the rest of PolyGuard does
not care what is inside the file:

    task == "detect"   -> predict() returns [(x1, y1, x2, y2, score, class name), ...]
    task == "classify" -> predict() returns (class name, score) for the whole frame

`open_model()` inspects the file (without running anything in it) and picks
the right back-end automatically.
"""
from __future__ import annotations

import os
import time

import importlib

import cv2
import numpy as np

from . import sniff as S

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ModelError(Exception):
    """A problem with the model file, worded for the person at the dashboard."""


def pick_device(torch, want: str) -> str:
    want = (want or "auto").lower()
    if want in ("auto", ""):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if want.isdigit():
        return f"cuda:{want}" if torch.cuda.is_available() else "cpu"
    return want


class Backend:
    kind = ""              # shown in the dashboard, e.g. "Faster R-CNN (ResNet-50 FPN)"
    arch = ""              # internal name, cached to make the next start faster
    task = "detect"
    names: list = []
    n_classes = 0          # 0 = not known in advance
    names_editable = False  # False when the file itself carries the class names

    def set_imgsz(self, imgsz: int):
        pass

    def predict(self, bgr, conf: float):
        raise NotImplementedError


# ----------------------------------------------------------------- Ultralytics
class UltralyticsBackend(Backend):
    def __init__(self, path, device="auto", imgsz=0, watch=None, task=None, fixed_size=False):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelError("the 'ultralytics' library is not installed: run  pip install ultralytics") from exc
        self.model = YOLO(path, task=task) if task else YOLO(path)
        self.fixed_size = bool(fixed_size)   # an exported model only accepts the size it was exported with
        names = self.model.names
        if isinstance(names, (list, tuple)):
            names = dict(enumerate(names))
        self._names_by_id = {int(k): str(v) for k, v in names.items()}
        task = str(getattr(self.model, "task", "detect") or "detect")
        self.task = "classify" if task == "classify" else "detect"
        self.kind = f"Ultralytics YOLO ({task})"
        self.arch = "ultralytics"
        self.device, self.imgsz = device, int(imgsz or 0)

        lookup = {v.lower(): k for k, v in self._names_by_id.items()}
        ids = [lookup[w.lower()] for w in (watch or []) if w.lower() in lookup]
        self._ids = ids or None
        self.names = [self._names_by_id[i] for i in (ids or sorted(self._names_by_id))]
        self.n_classes = len(self.names)

    def set_imgsz(self, imgsz):
        self.imgsz = int(imgsz or 0)

    def _kw(self):
        kw = {"verbose": False}
        if self.imgsz > 0 and self.task != "classify" and not self.fixed_size:
            kw["imgsz"] = self.imgsz
        if self.device and self.device != "auto":
            kw["device"] = self.device
        return kw

    def predict_pose(self, bgr, conf):
        """[(x1, y1, x2, y2, conf, keypoints)] where keypoints is a list of 17 (x, y, confidence)."""
        res = self.model.predict(bgr, conf=conf, **self._kw())[0]
        rows = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            kp = res.keypoints.data.cpu().numpy() if getattr(res, "keypoints", None) is not None else None
            for i, ((x1, y1, x2, y2), c) in enumerate(zip(xyxy, confs)):
                pts = [(float(a), float(b), float(d)) for a, b, d in kp[i]] if kp is not None and len(kp) > i and kp.shape[-1] >= 3 else None
                rows.append((float(x1), float(y1), float(x2), float(y2), float(c), pts))
        return rows

    def predict(self, bgr, conf):
        if self.task == "classify":
            res = self.model.predict(bgr, **self._kw())[0]
            return str(res.names[int(res.probs.top1)]), float(res.probs.top1conf)
        res = self.model.predict(bgr, conf=conf, classes=self._ids, **self._kw())[0]
        boxes = res.boxes if res.boxes is not None else getattr(res, "obb", None)
        rows = []
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                rows.append((float(x1), float(y1), float(x2), float(y2), float(c), str(res.names[int(k)])))
        return rows


# --------------------------------------------------------------- plain PyTorch
def find_detections(out):
    """Dig the [{'boxes','scores','labels'}] list out of whatever a detector returns."""
    if isinstance(out, dict) and "boxes" in out:
        return [out]
    if isinstance(out, (list, tuple)):
        if out and isinstance(out[0], dict) and "boxes" in out[0]:
            return out
        for item in out:
            found = find_detections(item)
            if found is not None:
                return found
    return None


class TorchBackend(Backend):
    names_editable = True

    def __init__(self, torch, net, task, n_classes, kind, arch="", device="auto", imgsz=0,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.torch, self.task, self.n_classes, self.kind, self.arch = torch, task, int(n_classes or 0), kind, arch
        self.dev = pick_device(torch, device)
        self.net = net.to(self.dev).eval()
        self.mean = np.array(mean, np.float32)
        self.std = np.array(std, np.float32)
        self.imgsz = 0
        self.set_imgsz(imgsz)

    def set_imgsz(self, imgsz):
        self.imgsz = int(imgsz or 0)
        if self.task == "detect":
            # R-CNN style detectors rescale the frame themselves; smaller = faster.
            tr = getattr(self.net, "transform", None)
            if tr is not None and hasattr(tr, "min_size") and not getattr(tr, "fixed_size", None):
                side = self.imgsz or (640 if self.dev.startswith("cuda") else 480)   # CPU: trade a little accuracy for speed
                try:
                    tr.min_size, tr.max_size = (side,), int(side * 5 / 3)
                except Exception:
                    pass

    def predict(self, bgr, conf):
        torch = self.torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            if self.task == "detect":
                tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0).to(self.dev)
                dets = find_detections(self.net([tensor]))
                rows = []
                if dets:
                    d = dets[0]
                    boxes = d["boxes"].detach().cpu().numpy()
                    scores = d["scores"].detach().cpu().numpy()
                    labels = d["labels"].detach().cpu().numpy().astype(int)
                    for (x1, y1, x2, y2), sc, lab in zip(boxes, scores, labels):
                        if sc < conf or lab < 1:  # label 0 is the background
                            continue
                        name = self.names[lab - 1] if lab - 1 < len(self.names) else f"class {lab}"
                        rows.append((float(x1), float(y1), float(x2), float(y2), float(sc), name))
                return rows

            side = self.imgsz or 224
            small = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            small = (small - self.mean) / self.std
            tensor = torch.from_numpy(np.ascontiguousarray(small.transpose(2, 0, 1))).unsqueeze(0).to(self.dev)
            logits = self.net(tensor)
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            logits = logits.float()
            if logits.shape[1] == 1:  # single output = "how sure is it that the thing is there"
                p = float(torch.sigmoid(logits[0, 0]))
                return (self.names[0] if self.names else "positive"), p
            probs = torch.softmax(logits, dim=1)[0]
            top = int(torch.argmax(probs))
            return (self.names[top] if top < len(self.names) else f"class {top}"), float(probs[top])


def probe(torch, net, side=224):
    """Feed blank images to an already-built network to learn what it is. -> (task, n_classes)"""
    net.eval()
    errors = []
    with torch.inference_mode():
        try:
            out = net(torch.zeros(1, 3, side, side))
            if isinstance(out, (list, tuple)) and out and hasattr(out[0], "dim") and not isinstance(out[0], dict):
                out = out[0]
            if hasattr(out, "dim") and out.dim() == 2:
                return "classify", int(out.shape[1])
            if find_detections(out) is not None:
                return "detect", 0
        except Exception as exc:
            errors.append(str(exc).strip().splitlines()[-1][:120] if str(exc).strip() else type(exc).__name__)
        try:
            out = net([torch.zeros(3, 256, 256)])
            if find_detections(out) is not None:
                return "detect", 0
        except Exception as exc:
            errors.append(str(exc).strip().splitlines()[-1][:120] if str(exc).strip() else type(exc).__name__)
    raise ModelError(
        "this model does not behave like an image classifier or an object detector "
        "(it must take one image and return class scores or boxes). " + (errors[0] if errors else ""))


# ------------------------------------------------------------------ clip models
CLIP_LAYOUTS = ("BTCHW", "BCTHW", "THWC_BGR")
# BTCHW / BCTHW: normalised float clips (batch, time, channels, h, w) or (batch, channels, time, h, w).
# THWC_BGR: raw video frames straight from OpenCV, (time, h, w, 3) uint8 BGR. Used by exports that carry their
# own preprocessing, such as TheftGuard (ResNet18 + MLP), which returns the probability of the positive class.


class ClipBackend(TorchBackend):
    """A TorchScript model that judges a short CLIP (for example 16 frames) instead of one picture.

    PolyGuard keeps the newest frames of the live video, picks `frames` of them spread evenly over the
    last `seconds` seconds (the same idea as the training notebooks, which sample evenly spaced frames
    from a video) and hands the stack to the model. The answer is a class and a score, like a classifier.
    """

    def __init__(self, torch, net, n_classes, clip, kind, device="auto", mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.frames = int(clip["frames"])
        self.size = int(clip["size"])
        self.layout = clip["layout"]
        self.seconds = float(clip.get("seconds", 2.0))
        self.clip = clip
        self.raw = self.layout == "THWC_BGR"       # model does its own resizing / normalising
        self.prob_out = bool(clip.get("prob"))     # model returns P(positive class) instead of class scores
        import collections
        self.buffer = collections.deque()          # (time, small RGB float frame)
        self.warmup = ""                           # text shown while the first clip is being collected
        super().__init__(torch, net, "classify", n_classes, kind, "clip", device=device, imgsz=self.size,
                         mean=mean, std=std)

    def set_imgsz(self, imgsz):
        self.imgsz = self.size   # a clip model has one fixed input size

    def reset(self):
        self.buffer.clear()

    def _stack(self, frames):
        """list of (S, S, 3) float arrays -> tensor in the layout the model expects."""
        torch = self.torch
        if self.raw:                                                 # T, H, W, 3 uint8 BGR, as the model wants
            return torch.from_numpy(np.ascontiguousarray(np.stack(frames))).to(self.dev)
        arr = np.stack(frames).astype(np.float32)                    # T, S, S, 3
        arr = (arr - self.mean) / self.std
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)   # T, 3, S, S
        t = t.unsqueeze(0)                                           # 1, T, 3, S, S
        if self.layout == "BCTHW":
            t = t.permute(0, 2, 1, 3, 4)
        return t.contiguous().to(self.dev)

    def predict(self, bgr, conf):
        torch = self.torch
        now = time.time()
        if self.raw:   # keep the shape of the picture; the model resizes and crops by itself
            h, w = bgr.shape[:2]
            scale = min(1.0, self.size / float(max(h, w)))
            small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) \
                if scale < 1.0 else bgr.copy()
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        self.buffer.append((now, small))
        while self.buffer and now - self.buffer[0][0] > self.seconds * 1.5:
            self.buffer.popleft()

        recent = [f for t, f in self.buffer if now - t <= self.seconds]
        span = (self.buffer[-1][0] - self.buffer[0][0]) if len(self.buffer) > 1 else 0.0
        if len(recent) < 2 or span < self.seconds * 0.6:
            return ("collecting frames", 0.0)                         # first seconds after start: not enough video yet
        idx = np.linspace(0, len(recent) - 1, self.frames).round().astype(int)
        clip = self._stack([recent[i] for i in idx])
        with torch.inference_mode():
            logits = self.net(clip)
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            logits = logits.float()
            if self.prob_out:                                        # already a probability of the positive class
                p = float(logits.reshape(-1)[0].clamp(0.0, 1.0))
                names = self.names if len(self.names) >= 2 else ["Normal", "Positive"]
                return (names[1], p) if p >= 0.5 else (names[0], 1.0 - p)
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            if logits.shape[1] == 1:
                p = float(torch.sigmoid(logits[0, 0]))
                return (self.names[0] if self.names else "positive"), p
            probs = torch.softmax(logits, dim=1)[0]
            top = int(torch.argmax(probs))
            return (self.names[top] if top < len(self.names) else f"class {top}"), float(probs[top])


def probe_clip(torch, net, hint=None):
    """Feed blank clips to a TorchScript model to learn how many frames, which size and which layout it wants.

    Returns ({"frames", "size", "layout", "seconds"}, n_classes). `hint` (from a .clip.json file next to the
    model) may fix any of these values; whatever is missing is searched for.
    """
    hint = hint or {}
    frames_try = [int(hint["frames"])] if hint.get("frames") else [16, 8, 32, 4, 12, 24]
    size_try = [int(hint["size"])] if hint.get("size") else [224, 112, 128, 160, 256, 299]
    layout_try = [hint["layout"]] if hint.get("layout") in CLIP_LAYOUTS else list(CLIP_LAYOUTS)
    net.eval()
    last = ""
    with torch.inference_mode():
        for frames in frames_try:
            for size in size_try:
                for layout in layout_try:
                    shape = (1, frames, 3, size, size) if layout == "BTCHW" else (1, 3, frames, size, size)
                    try:
                        out = net(torch.zeros(*shape))
                    except Exception as exc:
                        last = str(exc).strip().splitlines()[-1][:120] if str(exc).strip() else type(exc).__name__
                        continue
                    if isinstance(out, (list, tuple)) and out and hasattr(out[0], "dim"):
                        out = out[0]
                    if hasattr(out, "dim") and out.dim() in (1, 2):
                        n = int(out.shape[-1])
                        return ({"frames": frames, "size": size, "layout": layout,
                                 "seconds": float(hint.get("seconds", 2.0))}, n)
    # Exports with their own preprocessing (TheftGuard): raw BGR frames (T, H, W, 3) uint8 -> one probability.
    if hint.get("layout") in (None, "THWC_BGR"):
        with torch.inference_mode():
            for frames in frames_try:
                try:
                    out = net(torch.zeros(frames, 240, 320, 3, dtype=torch.uint8))
                except Exception as exc:
                    last = str(exc).strip().splitlines()[-1][:120] if str(exc).strip() else type(exc).__name__
                    continue
                if isinstance(out, (list, tuple)) and out and hasattr(out[0], "dim"):
                    out = out[0]
                if not hasattr(out, "numel"):
                    continue
                cfg = {"frames": frames, "size": int(hint.get("size", 320)), "layout": "THWC_BGR",
                       "seconds": float(hint.get("seconds", 2.0))}
                if out.numel() == 1 and 0.0 <= float(out.reshape(-1)[0]) <= 1.0:
                    return dict(cfg, prob=True), 2
                if out.dim() in (1, 2):
                    return cfg, int(out.shape[-1])
    raise ModelError("this model is not an image classifier, an object detector or a clip model "
                     "(a clip model takes a stack of frames such as 1 x 16 x 3 x 224 x 224 and returns class scores). "
                     + last)


def _clip_hint(path):
    """Optional settings file next to the model: <name>.clip.json, for example
    {"frames": 16, "size": 112, "layout": "BCTHW", "seconds": 2, "mean": [..], "std": [..]}"""
    import json
    side = os.path.splitext(path)[0] + ".clip.json"
    try:
        with open(side, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _safe_classes(class_paths):
    """Resolve the classes a pickled torchvision model needs; None if any is not from torch/torchvision."""
    resolved = []
    harmless = {"set": set, "frozenset": frozenset, "slice": slice, "dict": dict, "list": list, "tuple": tuple}
    for dotted in class_paths:
        mod_name, _, attr = dotted.rpartition(".")
        if mod_name in ("builtins", "__builtin__") and attr in harmless:
            resolved.append(harmless[attr])
            continue
        if not (mod_name.startswith("torch.nn") or mod_name.startswith("torchvision.") or mod_name == "torchvision"):
            return None
        try:
            obj = getattr(importlib.import_module(mod_name), attr)
        except Exception:
            return None
        is_math = mod_name in ("torch.nn.functional",) or mod_name.startswith("torchvision.ops")
        if not (isinstance(obj, type) or (callable(obj) and is_math)):
            return None
        resolved.append(obj)
    return resolved


def _try_clip(torch, net, hint, image_error):
    try:
        return probe_clip(torch, net, hint)
    except ModelError as clip_error:
        raise (image_error or clip_error)


EXPORT_HINT = "Ask whoever trained it to export it as TorchScript (see FOR_TEAMMATES.txt)."


def open_model(path, device="auto", imgsz=0, watch=None, prefer_arch=None, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    info = S.sniff(path)
    kind = info["kind"]

    if kind == S.ULTRALYTICS:
        return UltralyticsBackend(path, device, imgsz, watch)
    if kind == S.YOLOV5:
        raise ModelError("this file comes from the original YOLOv5 repository, which stores its own code inside "
                         "the file. Re-train or re-export it with the 'ultralytics' package, or export TorchScript.")
    if kind == S.UNKNOWN:
        raise ModelError("this is not a PyTorch model file. PolyGuard needs a .pt file "
                         "(YOLO, torchvision weights, or TorchScript).")

    try:
        import torch
        import torchvision  # noqa: F401
    except ImportError as exc:
        raise ModelError("PyTorch is not installed: run  pip install torch torchvision") from exc

    common = dict(device=device, imgsz=imgsz, mean=mean, std=std)

    if kind == S.TORCHSCRIPT and info.get("ultralytics_export"):
        # a YOLO model exported with  model.export(format="torchscript"): Ultralytics knows how to read it,
        # but only from a file ending in .torchscript, so open a copy under that name
        import hashlib, shutil, tempfile
        cache = os.path.join(tempfile.gettempdir(), "polyguard_torchscript")
        os.makedirs(cache, exist_ok=True)
        digest = hashlib.md5(f"{os.path.abspath(path)}|{os.path.getsize(path)}|{os.path.getmtime(path)}".encode()).hexdigest()[:10]
        copy = os.path.join(cache, f"{digest}.torchscript")
        if not os.path.exists(copy):
            shutil.copyfile(path, copy)
        return UltralyticsBackend(copy, device, imgsz, watch, task=info["ultralytics_export"]["task"], fixed_size=True)

    if kind == S.TORCHSCRIPT:
        net = torch.jit.load(path, map_location="cpu")
        hint = _clip_hint(path)
        if hint is None:
            try:
                task, n = probe(torch, net, imgsz or 224)
                return TorchBackend(torch, net, task, n,
                                    f"TorchScript {'classifier' if task == 'classify' else 'detector'}",
                                    "torchscript", **common)
            except ModelError as image_error:
                clip_cfg, n = _try_clip(torch, net, None, image_error)
        else:
            clip_cfg, n = _try_clip(torch, net, hint, None)
        clip_common = dict(common)
        if hint and hint.get("mean"):
            clip_common["mean"] = tuple(hint["mean"])
        if hint and hint.get("std"):
            clip_common["std"] = tuple(hint["std"])
        clip_common.pop("imgsz", None)
        return ClipBackend(torch, net, n, clip_cfg,
                           f"TorchScript clip model ({clip_cfg['frames']} frames)", **clip_common)

    if kind == S.MODEL_PICKLE:
        allowed = _safe_classes(info["classes"])
        if allowed is None:
            own = [c for c in info["classes"]
                   if not c.startswith(("torch.", "torchvision.", "builtins.", "__builtin__."))][:3]
            raise ModelError("this file was saved as a whole Python object and needs its original code to open ("
                             + ", ".join(own or info["classes"][:3]) + "). " + EXPORT_HINT)
        with torch.serialization.safe_globals(allowed):
            obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            inner = next((v for v in obj.values() if isinstance(v, torch.nn.Module)), None)
            obj = inner if inner is not None else obj
        if isinstance(obj, torch.nn.Module):
            task, n = probe(torch, obj, imgsz or 224)
            label = type(obj).__name__
            return TorchBackend(torch, obj, task, n, f"{label} ({'classifier' if task == 'classify' else 'detector'})",
                                "pickled", **common)
        raw = obj
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)

    from . import archs
    try:
        net, task, n, label, ctor = archs.rebuild(torch, raw, side=(imgsz or 224), prefer=prefer_arch)
    except archs.NoMatch as exc:
        raise ModelError(str(exc)) from exc
    return TorchBackend(torch, net, task, n, label, ctor, **common)
