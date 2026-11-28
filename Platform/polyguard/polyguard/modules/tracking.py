"""A small object tracker shared by the danger zone, fall detection and the 'stays' rule."""
from __future__ import annotations


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class Tracker:
    """Small tracker: each box gets the ID of the track that was expected to be there.

    A track remembers its last box and its speed, so two people crossing paths
    keep their own IDs.
    """

    def __init__(self, forget_after: float = 1.0):
        self.forget_after = forget_after
        self.tracks = {}   # id -> {"box": (x1, y1, x2, y2), "vel": (vx, vy), "seen": timestamp}
        self.next_id = 1

    def reset(self):
        self.tracks.clear()
        self.next_id = 1

    def update(self, boxes, now):
        """boxes: [(x1, y1, x2, y2), ...] -> list of IDs in the same order."""
        for tid in [t for t, tr in self.tracks.items() if now - tr["seen"] > self.forget_after]:
            del self.tracks[tid]
        pairs = []
        for tid, tr in self.tracks.items():
            dt = min(now - tr["seen"], 1.0)   # don't extrapolate far when frames are slow
            dx, dy = tr["vel"][0] * dt, tr["vel"][1] * dt
            tb = tr["box"]
            expected = (tb[0] + dx, tb[1] + dy, tb[2] + dx, tb[3] + dy)
            ex, ey = (expected[0] + expected[2]) / 2, (expected[1] + expected[3]) / 2
            for i, box in enumerate(boxes):
                size = max(box[2] - box[0], box[3] - box[1], 1.0)
                overlap = _iou(box, expected)
                dist = (((box[0] + box[2]) / 2 - ex) ** 2 + ((box[1] + box[3]) / 2 - ey) ** 2) ** 0.5 / size
                if overlap >= 0.1 or dist < 0.75:   # where expected, or within ~3/4 of its own size
                    pairs.append((overlap - dist, i, tid))
        ids, used = [None] * len(boxes), set()
        for _score, i, tid in sorted(pairs, reverse=True):
            if ids[i] is None and tid not in used:
                ids[i] = tid
                used.add(tid)
        for i, box in enumerate(boxes):
            box = tuple(box)
            if ids[i] is None:
                ids[i] = self.next_id
                self.next_id += 1
                vel = (0.0, 0.0)
            else:
                old = self.tracks[ids[i]]
                dt = max(now - old["seen"], 1e-3)
                ob = old["box"]
                vx = ((box[0] + box[2]) - (ob[0] + ob[2])) / 2 / dt
                vy = ((box[1] + box[3]) - (ob[1] + ob[3])) / 2 / dt
                vel = (0.5 * old["vel"][0] + 0.5 * vx, 0.5 * old["vel"][1] + 0.5 * vy)   # smoothed
            self.tracks[ids[i]] = {"box": box, "vel": vel, "seen": now}
        return ids
