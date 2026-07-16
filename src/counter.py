from collections import defaultdict

import numpy as np

from .config import MIN_CONFIRM_FRAMES, REENTRY_IOU_THRESH


def iou(a, b):
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


class OnceCounter:
    """Counts each physical object exactly once when it crosses the line.

    The tricky part is not counting the same object twice when ByteTrack
    loses it and re-acquires it with a new id. To handle that we keep
    "ghost" boxes of everything already counted, and if a new id crosses
    the line while overlapping a ghost we assume it's the same object.

    Also requires a track to survive min_confirm frames first, otherwise
    a single flickery false detection near the line could count.
    Only counts top-to-bottom crossings.
    """

    def __init__(self, line_y, min_confirm_frames=MIN_CONFIRM_FRAMES,
                 reentry_iou_thresh=REENTRY_IOU_THRESH):
        self.line_y = line_y
        self.min_confirm = min_confirm_frames
        self.reentry_thresh = reentry_iou_thresh

        self._frame_count = defaultdict(int)  # tid -> consecutive frames seen
        self._prev_cy = {}                    # tid -> centroid y from last frame
        self._counted_ids = set()
        self._ghost_boxes = []                # boxes of already-counted objects
        self.count = 0

    def update(self, detections):
        """Feed one frame of tracker output. Returns the ids counted this
        frame so the caller can highlight them."""
        newly_counted = set()

        if detections.tracker_id is None or len(detections) == 0:
            self._drop_gone_tracks(set())
            return newly_counted

        active = {int(t) for t in detections.tracker_id}
        self._drop_gone_tracks(active)

        for i, tid in enumerate(detections.tracker_id):
            tid = int(tid)
            box = detections.xyxy[i]
            cy = float((box[1] + box[3]) / 2)

            self._frame_count[tid] += 1

            if tid in self._counted_ids:
                # already counted, just keep its ghost box fresh
                self._update_ghost(box)
                self._prev_cy[tid] = cy
                continue

            if self._frame_count[tid] < self.min_confirm:
                self._prev_cy[tid] = cy
                continue

            prev_cy = self._prev_cy.get(tid, cy)
            crossed = prev_cy < self.line_y <= cy
            self._prev_cy[tid] = cy

            if not crossed:
                continue

            if self._is_reentry(box):
                # same object came back with a new tracker id -> don't recount
                self._counted_ids.add(tid)
                self._ghost_boxes.append(box.copy())
                continue

            self._counted_ids.add(tid)
            self._ghost_boxes.append(box.copy())
            self.count += 1
            newly_counted.add(tid)

        return newly_counted

    def _drop_gone_tracks(self, active):
        for t in [t for t in self._frame_count if t not in active]:
            del self._frame_count[t]
            self._prev_cy.pop(t, None)

    def _is_reentry(self, box):
        return any(iou(box, g) >= self.reentry_thresh for g in self._ghost_boxes)

    def _update_ghost(self, box):
        if not self._ghost_boxes:
            return
        best = max(range(len(self._ghost_boxes)), key=lambda i: iou(box, self._ghost_boxes[i]))
        self._ghost_boxes[best] = box.copy()
