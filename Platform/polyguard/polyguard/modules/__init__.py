"""Module registry.

`model` handles every neural network that comes as a .pt file (the kind of
model is recognised automatically), `zone` adds the person-inside-a-zone rule.

To add a different kind of intelligence (for example baby-cry audio):
  1. create a class that extends DetectionModule and implements load() / infer()
  2. register it below under a type name
  3. use that type name in config.yaml
"""
from __future__ import annotations

from .base import Detection, DetectionModule, ModuleResult
from .danger_zone import DangerZoneModule
from .model_module import ModelModule
from .fall import FallModule

MODULE_TYPES = {
    "model": ModelModule,
    "zone": DangerZoneModule,
    "fall": FallModule,
    # older names, kept so existing config files keep working
    "auto": ModelModule,
    "yolo": ModelModule,
    "torch": ModelModule,
}


def _pose_or(kind, cfg, base_dir):
    """A YOLO *pose* model (body key-points) becomes a fall detector automatically."""
    import os
    from .sniff import sniff
    rel = cfg.get("weights") or ""
    path = rel if os.path.isabs(rel) else os.path.join(base_dir, rel)
    if rel and os.path.isfile(path) and sniff(path).get("task") == "pose":
        return "fall"
    return kind


def build_module(cfg: dict, base_dir: str, inference: dict | None = None) -> DetectionModule:
    kind = cfg.get("type", "model")
    if kind in ("model", "auto", "yolo"):
        kind = _pose_or(kind, cfg, base_dir)
    if kind not in MODULE_TYPES:
        raise ValueError(f"Unknown module type '{kind}' for module '{cfg.get('key')}'")
    return MODULE_TYPES[kind](cfg, base_dir, inference)


__all__ = ["Detection", "DetectionModule", "ModuleResult", "MODULE_TYPES", "build_module"]
