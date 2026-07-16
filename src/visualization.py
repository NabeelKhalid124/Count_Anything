import cv2

from .config import (
    BOX_FONT_SCALE, BOX_FONT_THICK,
    CATEGORIES, CATEGORY_COLORS_BGR,
    PANEL_FONT, PANEL_FONT_SCALE, PANEL_FONT_THICK,
    PANEL_LINE_H, PANEL_PAD, PANEL_WIDTH,
)


def draw_counting_line(frame, line_y):
    h, w = frame.shape[:2]

    # thick yellow line with white dashes on top so it shows on any background
    cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 255), 3)
    x = 0
    while x < w:
        cv2.line(frame, (x, line_y), (min(x + 30, w), line_y), (255, 255, 255), 1)
        x += 50

    label = "COUNT LINE"
    (tw, th), _ = cv2.getTextSize(label, PANEL_FONT, 0.65, 2)
    cv2.rectangle(frame, (w - tw - 12, line_y - th - 8), (w - 4, line_y + 4), (0, 255, 255), -1)
    cv2.putText(frame, label, (w - tw - 8, line_y - 4), PANEL_FONT, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    return frame


def draw_boxes_for_category(frame, detections, category, color, newly_counted):
    if len(detections) == 0:
        return frame

    for i in range(len(detections)):
        x1, y1, x2, y2 = detections.xyxy[i].astype(int)
        tid = int(detections.tracker_id[i]) if detections.tracker_id is not None else i + 1

        # thicker box + prefix on the frame where the object gets counted
        thickness = 4 if tid in newly_counted else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = f"{category} #{tid}"
        if tid in newly_counted:
            label = "[COUNTED] " + label

        (tw, th), _ = cv2.getTextSize(label, PANEL_FONT, BOX_FONT_SCALE, BOX_FONT_THICK)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4), PANEL_FONT, BOX_FONT_SCALE,
                    (0, 0, 0), BOX_FONT_THICK, cv2.LINE_AA)
    return frame


def draw_count_panel(frame, total_counts, fps, frame_idx):
    """Semi-transparent panel in the top left with running totals."""
    lines = [
        ("OBJECT TOTALS (unique)", None, True),
        ("=" * 26, None, False),
    ]
    grand = 0
    for cat in CATEGORIES:
        n = total_counts.get(cat, 0)
        grand += n
        lines.append((f"  {cat:<16} {n:>4}", CATEGORY_COLORS_BGR.get(cat, (255, 255, 255)), False))

    lines.append(("-" * 26, None, False))
    lines.append((f"  {'TOTAL':<16} {grand:>4}", (255, 255, 255), True))
    lines.append(("-" * 26, None, False))
    lines.append((f"  Frame {frame_idx:<7} {fps:.1f} fps", None, False))

    panel_h = PANEL_PAD * 2 + PANEL_LINE_H * len(lines)

    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + PANEL_WIDTH, 8 + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(frame, (8, 8), (8 + PANEL_WIDTH, 8 + panel_h), (100, 100, 100), 1)

    for i, (text, color, bold) in enumerate(lines):
        y = 8 + PANEL_PAD + (i + 1) * PANEL_LINE_H - 6
        cv2.putText(frame, text, (18, y), PANEL_FONT, PANEL_FONT_SCALE,
                    color or (210, 210, 210),
                    PANEL_FONT_THICK + 1 if bold else PANEL_FONT_THICK, cv2.LINE_AA)

    return frame
