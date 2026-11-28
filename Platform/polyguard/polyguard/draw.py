"""Drawing: zones, boxes, labels and the alert banner on top of a frame."""
from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
NEUTRAL = (200, 200, 200)
TONES = {"ok": (80, 200, 60), "warn": (0, 165, 255), "alert": (40, 40, 235)}  # BGR


def hex_to_bgr(color: str):
    c = (color or "#3aa0ff").lstrip("#")
    if len(c) != 6:
        c = "3aa0ff"
    try:
        r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    except ValueError:
        r, g, b = 58, 160, 255
    return (b, g, r)


def _text_color(bgr):
    b, g, r = bgr
    return (20, 20, 20) if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else (255, 255, 255)


def _tag(img, text, x, y, bgr, scale, above=True):
    """Filled label; (x, y) is the box corner it is attached to."""
    thick = 1 if scale < 0.75 else 2
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    pad = int(4 * scale) + 2
    h, w = img.shape[:2]
    top = y - th - base - 2 * pad if above else y
    if top < 0:
        top = y
    x = int(max(0, min(x, w - tw - 2 * pad)))
    top = int(max(0, min(top, h - th - base - 2 * pad)))
    cv2.rectangle(img, (x, top), (x + tw + 2 * pad, top + th + base + 2 * pad), bgr, -1)
    cv2.putText(img, text, (x + pad, top + pad + th), FONT, scale, _text_color(bgr), thick, cv2.LINE_AA)
    return top + th + base + 2 * pad


# body key-point pairs joined by a line (COCO order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles)
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def annotate(frame, modules, results):
    """Draw every enabled module's zone and latest result. Modifies `frame`."""
    h, w = frame.shape[:2]
    scale = max(0.45, w / 1280.0 * 0.6)
    line = max(2, int(round(w / 640.0)))

    # zones (drawn first so boxes sit on top)
    for m in modules:
        if not m.enabled or len(m.zone) < 3:
            continue
        bgr = hex_to_bgr(m.color)
        poly = np.array([[p[0] * w, p[1] * h] for p in m.zone], dtype=np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], bgr)
        cv2.addWeighted(overlay, 0.28 if m.alerting else 0.14, frame, 0.72 if m.alerting else 0.86, 0, frame)
        cv2.polylines(frame, [poly], True, bgr, line, cv2.LINE_AA)
        top = poly[poly[:, 1].argmin()]
        zone_label = m.name if "zone" in m.name.lower() else f"{m.name} zone"
        _tag(frame, zone_label, int(top[0]), int(top[1]), bgr, scale * 0.85)

    banner_y = 8
    alerts = []
    for m in modules:
        if not m.enabled:
            continue
        res = results.get(m.key)
        bgr = hex_to_bgr(m.color)
        if m.alerting:
            alerts.append(m)
        if res is None:
            continue
        for d in res.detections:
            x1, y1, x2, y2 = (int(round(v)) for v in d.box)
            color = TONES.get(d.tone) or (bgr if d.alert else NEUTRAL)
            strong = d.alert or d.tone in ("warn", "alert")
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, line if strong else max(1, line - 1), cv2.LINE_AA)
            _tag(frame, d.text or f"{d.label} {d.conf * 100:.0f}%", x1, y1, color, scale)
            if d.kps:
                for a, b in SKELETON:
                    if d.kps[a][2] >= 0.3 and d.kps[b][2] >= 0.3:
                        cv2.line(frame, (int(d.kps[a][0]), int(d.kps[a][1])), (int(d.kps[b][0]), int(d.kps[b][1])), color, max(2, line - 1), cv2.LINE_AA)
                for px, py, pc in d.kps:
                    if pc >= 0.3:
                        cv2.circle(frame, (int(px), int(py)), max(2, line), (255, 255, 255), -1, cv2.LINE_AA)
        if res.banner:  # whole-frame (classification) result
            banner_y = _tag(frame, f"{m.name}: {res.banner}", 8, banner_y,
                            bgr if res.alert else (70, 70, 70), scale, above=False) + 6

    if alerts:
        red = (40, 40, 230)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), red, line * 3)
        text = "ALERT: " + ", ".join(m.name for m in alerts)
        big = scale * 1.25
        (tw, th), base = cv2.getTextSize(text, FONT, big, 2)
        x = max(0, (w - tw) // 2 - 12)
        y = h - th - base - 30
        cv2.rectangle(frame, (x, y), (min(w, x + tw + 24), y + th + base + 18), red, -1)
        cv2.putText(frame, text, (x + 12, y + th + 9), FONT, big, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def placeholder(message: str, width: int = 960, height: int = 540):
    img = np.full((height, width, 3), 24, dtype=np.uint8)
    title = "NO SIGNAL"
    (tw, th), _ = cv2.getTextSize(title, FONT, 1.2, 2)
    cv2.putText(img, title, ((width - tw) // 2, height // 2 - 10), FONT, 1.2, (150, 150, 150), 2, cv2.LINE_AA)
    message = (message or "")[:90]
    (tw, th), _ = cv2.getTextSize(message, FONT, 0.55, 1)
    cv2.putText(img, message, ((width - tw) // 2, height // 2 + 30), FONT, 0.55, (120, 120, 120), 1, cv2.LINE_AA)
    return img
