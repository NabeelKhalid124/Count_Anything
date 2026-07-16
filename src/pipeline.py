from trackers import ByteTrackTracker

from .config import BYTETRACK_KWARGS, CATEGORIES, CATEGORY_COLORS_BGR, MAX_SIZE
from .counter import OnceCounter
from .detection import detect_category, frame_to_pil
from .visualization import draw_boxes_for_category, draw_counting_line


def build_trackers():
    # separate tracker per category so ids don't clash between classes
    return {cat: ByteTrackTracker(**BYTETRACK_KWARGS) for cat in CATEGORIES}


def build_counters(line_y):
    return {cat: OnceCounter(line_y=line_y) for cat in CATEGORIES}


def process_frame(frame, model, tokenizer, processor, trackers, counters, line_y):
    """detect -> track -> count -> annotate, for every category.
    Returns the annotated frame and the running totals."""
    pil_img, scale = frame_to_pil(frame, MAX_SIZE)
    totals = {}

    for category in CATEGORIES:
        detections = detect_category(model, tokenizer, processor, pil_img, scale, category)
        detections = trackers[category].update(detections, frame=frame)

        newly_counted = counters[category].update(detections)
        totals[category] = counters[category].count

        frame = draw_boxes_for_category(frame, detections, category,
                                        CATEGORY_COLORS_BGR[category], newly_counted)

    # line goes on last so it stays visible over the boxes
    frame = draw_counting_line(frame, line_y)
    return frame, totals
