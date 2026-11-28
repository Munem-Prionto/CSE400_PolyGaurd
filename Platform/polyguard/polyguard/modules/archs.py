"""Rebuild a network from weights alone.

A weights-only .pt file (a state_dict) does not say which architecture it
belongs to, but its layer names and shapes do. This module compares them with
the standard torchvision architectures and rebuilds the matching one, with
the right number of classes, so nothing has to be configured by hand.

Detectors : Faster R-CNN (ResNet / MobileNetV3 backbones, v1 and v2), Mask R-CNN,
            RetinaNet, FCOS, SSD300, SSDlite
Classifiers: ResNet, ResNeXt, Wide ResNet, MobileNet V2/V3, EfficientNet (+V2),
            DenseNet, VGG, AlexNet, SqueezeNet, ShuffleNet, MNASNet, ConvNeXt,
            RegNet, ViT, Swin; with the standard head or a custom Linear head
"""
from __future__ import annotations

from collections import OrderedDict

NBT = "num_batches_tracked"

# Names of torchvision classifier constructors, grouped by a layer name that
# only that family has. Families are tried in order; inside a family every
# architecture is tried until one fits the file exactly.
CLASSIFIER_FAMILIES = [
    ("layer1.0.conv1.weight", ["resnet50", "resnet18", "resnet34", "resnet101", "resnet152",
                               "resnext50_32x4d", "wide_resnet50_2", "resnext101_32x8d", "wide_resnet101_2"]),
    ("features.conv0.weight", ["densenet121", "densenet169", "densenet201", "densenet161"]),
    ("features.0.0.weight", ["mobilenet_v2", "efficientnet_b0", "mobilenet_v3_large", "mobilenet_v3_small",
                             "efficientnet_b1", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4",
                             "efficientnet_v2_s", "convnext_tiny", "efficientnet_b5", "efficientnet_v2_m",
                             "convnext_small", "swin_t", "efficientnet_b6", "efficientnet_b7", "convnext_base",
                             "swin_s", "swin_b", "efficientnet_v2_l"]),
    ("features.0.weight", ["vgg16", "vgg19", "vgg11", "vgg13", "vgg16_bn", "vgg19_bn", "vgg11_bn", "vgg13_bn",
                           "alexnet", "squeezenet1_1", "squeezenet1_0"]),
    ("stage2.0.branch1.0.weight", ["shufflenet_v2_x1_0", "shufflenet_v2_x0_5", "shufflenet_v2_x1_5",
                                   "shufflenet_v2_x2_0"]),
    ("layers.0.weight", ["mnasnet1_0", "mnasnet0_5", "mnasnet0_75", "mnasnet1_3"]),
    ("stem.0.weight", ["regnet_y_400mf", "regnet_y_800mf", "regnet_x_400mf", "regnet_x_800mf",
                       "regnet_y_1_6gf", "regnet_x_1_6gf", "regnet_y_3_2gf", "regnet_x_3_2gf"]),
    ("conv_proj.weight", ["vit_b_16", "vit_b_32", "vit_l_16"]),
]

PRETTY = {
    "fasterrcnn_resnet50_fpn": "Faster R-CNN (ResNet-50 FPN)",
    "fasterrcnn_resnet50_fpn_v2": "Faster R-CNN v2 (ResNet-50 FPN)",
    "fasterrcnn_mobilenet_v3_large_fpn": "Faster R-CNN (MobileNetV3 FPN)",
    "maskrcnn_resnet50_fpn": "Mask R-CNN (ResNet-50 FPN)",
    "maskrcnn_resnet50_fpn_v2": "Mask R-CNN v2 (ResNet-50 FPN)",
    "retinanet_resnet50_fpn": "RetinaNet (ResNet-50 FPN)",
    "retinanet_resnet50_fpn_v2": "RetinaNet v2 (ResNet-50 FPN)",
    "fcos_resnet50_fpn": "FCOS (ResNet-50 FPN)",
    "ssd300_vgg16": "SSD300 (VGG16)",
    "ssdlite320_mobilenet_v3_large": "SSDlite (MobileNetV3)",
}


class NoMatch(Exception):
    pass


def _keep_meta(new, src, strip=()):
    """Carry over PyTorch's per-layer version info, which some layers need in order to load."""
    meta = getattr(src, "_metadata", None)
    if meta is not None:
        fixed = OrderedDict()
        for k, v in meta.items():
            for junk in strip:
                if k.startswith(junk):
                    k = k[len(junk):]
                elif k == junk[:-1]:
                    k = ""
            fixed.setdefault(k, v)
        new._metadata = fixed
    return new


def clean_state_dict(obj) -> OrderedDict:
    """Accept a bare state_dict or a training checkpoint that contains one."""
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model_state", "model", "net", "weights"):
            inner = obj.get(key)
            if isinstance(inner, dict) and inner and all(hasattr(v, "shape") for v in inner.values()):
                obj = inner
                break
    if not isinstance(obj, dict) or not obj or not all(hasattr(v, "shape") for v in obj.values()):
        raise NoMatch("this file does not contain model weights")
    out = OrderedDict()
    for k, v in obj.items():
        k = str(k)
        for junk in ("module.", "_orig_mod."):  # added by DataParallel / torch.compile
            if k.startswith(junk):
                k = k[len(junk):]
        out[k] = v
    return _keep_meta(out, obj, ("module.", "_orig_mod."))


def _try_load(net, state) -> bool:
    """True if `state` fits `net` exactly (batch-norm counters may be absent)."""
    try:
        missing, unexpected = net.load_state_dict(state, strict=False)
    except Exception:
        return False
    return not unexpected and all(k.endswith(NBT) for k in missing)


# ------------------------------------------------------------------ detectors
def _detector_plans(shapes: dict):
    """Yield (constructor name, number of classes incl. background, extra) the file could be."""
    has = shapes.__contains__
    if has("roi_heads.box_predictor.cls_score.weight"):
        n = int(shapes["roi_heads.box_predictor.cls_score.weight"][0])
        v2 = has("roi_heads.box_head.0.0.weight")
        if has("roi_heads.mask_predictor.mask_fcn_logits.weight"):
            yield ("maskrcnn_resnet50_fpn_v2" if v2 else "maskrcnn_resnet50_fpn"), n, None
        elif has("backbone.body.0.0.weight"):
            yield "fasterrcnn_mobilenet_v3_large_fpn", n, None
        elif v2:
            yield "fasterrcnn_resnet50_fpn_v2", n, None
        else:
            yield "fasterrcnn_resnet50_fpn", n, None
            for depth in ("resnet101", "resnet34", "resnet18", "resnet152"):
                yield "fasterrcnn_resnet50_fpn", n, depth
    elif has("head.classification_head.cls_logits.weight"):
        out = int(shapes["head.classification_head.cls_logits.weight"][0])
        if has("head.regression_head.bbox_ctrness.weight"):
            yield "fcos_resnet50_fpn", out, None
        else:
            v2 = has("head.classification_head.conv.0.1.weight")
            yield ("retinanet_resnet50_fpn_v2" if v2 else "retinanet_resnet50_fpn"), out // 9, None
    elif has("head.classification_head.module_list.0.weight") and has("backbone.features.0.weight"):
        yield "ssd300_vgg16", int(shapes["head.classification_head.module_list.0.weight"][0]) // 4, None
    elif has("head.classification_head.module_list.0.1.weight"):
        yield "ssdlite320_mobilenet_v3_large", int(shapes["head.classification_head.module_list.0.1.weight"][0]) // 6, None


def _build_detector(state):
    from torchvision.models import detection

    shapes = {k: tuple(v.shape) for k, v in state.items()}
    for name, n_classes, depth in _detector_plans(shapes):
        try:
            if depth:  # Faster R-CNN on a different ResNet depth
                from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
                net = detection.FasterRCNN(resnet_fpn_backbone(backbone_name=depth, weights=None), num_classes=n_classes)
                label = f"Faster R-CNN ({depth.replace('resnet', 'ResNet-')} FPN)"
            else:
                net = getattr(detection, name)(weights=None, weights_backbone=None, num_classes=n_classes)
                label = PRETTY.get(name, name)
        except Exception:
            continue
        if _try_load(net, state):
            return net, n_classes - 1, label, name  # torchvision counts the background as class 0
    return None


# ---------------------------------------------------------------- classifiers
def _head_layers(torch, head_items):
    """Rebuild a custom classification head (Linear / BatchNorm1d layers) from its weights."""
    nn = torch.nn
    groups = OrderedDict()
    for key, tensor in head_items:
        layer, _, param = key.rpartition(".")
        groups.setdefault(layer, {})[param] = tensor
    layers, sd, n_linear = [], OrderedDict(), 0
    total_linear = sum(1 for g in groups.values() if "weight" in g and g["weight"].dim() == 2)
    if total_linear == 0:
        raise NoMatch("custom head has no Linear layer")
    for params in groups.values():
        w = params.get("weight")
        if w is not None and w.dim() == 2:
            layer = nn.Linear(w.shape[1], w.shape[0], bias="bias" in params)
            n_linear += 1
        elif w is not None and w.dim() == 1 and "running_mean" in params:
            layer = nn.BatchNorm1d(w.shape[0])
        else:
            raise NoMatch("custom head has a layer type PolyGuard cannot rebuild")
        idx = len(layers)
        layers.append(layer)
        for pname, tensor in params.items():
            sd[f"{idx}.{pname}"] = tensor
        if isinstance(layer, nn.Linear) and n_linear < total_linear:
            layers.append(nn.ReLU())  # the usual activation between Linear layers
    head = nn.Sequential(*layers)
    head.load_state_dict(sd, strict=True)
    return head, int(layers[-1].out_features) if isinstance(layers[-1], nn.Linear) else None


def _prefix_variants(state):
    """The file as-is, then with one wrapper prefix removed ('backbone.', 'model.', ...)."""
    yield "", state
    firsts = []
    for k in state:
        p = k.split(".", 1)[0]
        if p not in firsts:
            firsts.append(p)
    for p in firsts[:4]:
        stripped = OrderedDict((k[len(p) + 1:] if k.startswith(p + ".") else k, v) for k, v in state.items())
        if len(stripped) == len(state):
            yield p, _keep_meta(stripped, state, (p + ".",))


def _get_parent(net, path):
    parent = net
    parts = path.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part) if not part.isdigit() else parent[int(part)]
    return parent, parts[-1]


def _fit_classifier(torch, ctor_name, state, side):
    from torchvision import models

    nn = torch.nn
    net = getattr(models, ctor_name)(weights=None)
    own = net.state_dict()
    same = [k for k, v in state.items() if k in own and tuple(own[k].shape) == tuple(v.shape)]
    same_set = set(same)
    file_rest = [(k, v) for k, v in state.items() if k not in same_set]
    net_rest = [k for k in own if k not in same_set and not k.endswith(NBT)]
    if not same:
        return None

    if not file_rest and not net_rest:
        model = net  # an untouched torchvision model
        if not _try_load(model, state):
            return None
    elif file_rest and {k for k, _ in file_rest} == set(net_rest):
        # Same layer names, different sizes: the last layer was swapped for the new number of classes.
        layers = OrderedDict()
        for key, tensor in file_rest:
            path, _, param = key.rpartition(".")
            layers.setdefault(path, {})[param] = tensor
        for path, params in layers.items():
            w = params.get("weight")
            if w is None:
                return None
            if w.dim() == 2:
                new = nn.Linear(w.shape[1], w.shape[0], bias="bias" in params)
            elif w.dim() == 4:
                new = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=tuple(w.shape[2:]), bias="bias" in params)
            else:
                return None
            parent, leaf = _get_parent(net, path)
            if leaf.isdigit():
                parent[int(leaf)] = new
            else:
                setattr(parent, leaf, new)
        model = net
        if not _try_load(model, state):
            return None
    else:
        # A custom head under its own name: keep the torchvision body, rebuild the head from the file.
        net_heads = {k.split(".", 1)[0] for k in net_rest}
        if len(net_heads) != 1 or not file_rest:
            return None
        attr = next(iter(net_heads))
        if list(net._modules)[-1] != attr:
            return None
        setattr(net, attr, nn.Identity())
        if not _try_load(net, _keep_meta(OrderedDict((k, state[k]) for k in same), state)):
            return None
        head, _ = _head_layers(torch, file_rest)

        class WithHead(nn.Module):
            def __init__(self, body, head):
                super().__init__()
                self.body, self.head = body, head

            def forward(self, x):
                x = self.body(x)
                if x.dim() > 2:
                    x = nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
                return self.head(x)

        model = WithHead(net, head)

    model.eval()
    with torch.inference_mode():
        out = model(torch.zeros(1, 3, side, side))
    if not hasattr(out, "dim") or out.dim() != 2:
        return None
    return model, int(out.shape[1])


def _build_classifier(torch, state, side, prefer=None):
    for _prefix, variant in _prefix_variants(state):
        keys = variant.keys()
        for marker, ctors in CLASSIFIER_FAMILIES:
            if marker not in keys:
                continue
            order = ([prefer] if prefer in ctors else []) + [c for c in ctors if c != prefer]
            for ctor in order:
                try:
                    fit = _fit_classifier(torch, ctor, variant, side)
                except Exception:
                    fit = None  # this architecture does not fit the file: try the next one
                if fit:
                    model, n_out = fit
                    return model, n_out, ctor.replace("_", " "), ctor
    return None


# ----------------------------------------------------------------- entry point
def rebuild(torch, raw, side: int = 224, prefer: str | None = None):
    """-> (network, task, number of classes, readable name, constructor name)"""
    state = clean_state_dict(raw)
    found = _build_detector(state)
    if found:
        net, n, label, ctor = found
        return net, "detect", n, label, ctor
    found = _build_classifier(torch, state, side, prefer)
    if found:
        net, n, label, ctor = found
        return net, "classify", n, label + " classifier", ctor
    first = next(iter(state))
    raise NoMatch(
        "PolyGuard could not match these weights to a known architecture (first layer: '" + first + "'). "
        "Ask whoever trained it to export it as TorchScript: see FOR_TEAMMATES.txt")
