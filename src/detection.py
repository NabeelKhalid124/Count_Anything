import re

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image

from .config import CATEGORY_QUERIES, GENERATE_KWARGS

# the model outputs boxes normalized to 0-1000, like <box><120><340><560><900></box>
BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


def frame_to_pil(frame, max_size):
    """BGR frame -> resized PIL image. Returns (pil, scale) so we can map
    boxes back to the original resolution later."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    w, h = pil.size
    scale = min(max_size / w, max_size / h, 1.0)
    if scale < 1.0:
        pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return pil, scale


def run_vlm_inference(model, tokenizer, processor, pil_img, query):
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": pil_img},
            {"type": "text", "text": f"Locate all {query} in the image."},
        ],
    }]
    text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    imgs, vids = processor.process_vision_info(messages)
    inputs = processor(text=[text], images=imgs, videos=vids, return_tensors="pt").to("cuda")
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        raw = model.generate(
            pixel_values=inputs["pixel_values"],
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws"),
            tokenizer=tokenizer,
            **GENERATE_KWARGS,
        )

    del inputs
    torch.cuda.empty_cache()
    return raw[0] if isinstance(raw, tuple) else raw


def parse_boxes(answer, img_w, img_h):
    boxes = []
    for m in BOX_RE.finditer(answer):
        x1, y1, x2, y2 = (int(g) / 1000 for g in m.groups())
        boxes.append({
            "x1": x1 * img_w, "y1": y1 * img_h,
            "x2": x2 * img_w, "y2": y2 * img_h,
        })
    return boxes


def rescale_boxes(boxes, scale):
    # undo the resize we did before feeding the VLM
    if scale >= 1.0:
        return boxes
    return [{k: v / scale for k, v in b.items()} for b in boxes]


def boxes_to_sv_detections(boxes):
    if not boxes:
        return sv.Detections.empty()
    xyxy = np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in boxes], dtype=np.float32)
    # the VLM doesn't give confidences, so just use 1.0 for everything
    return sv.Detections(
        xyxy=xyxy,
        confidence=np.ones(len(boxes), dtype=np.float32),
        class_id=np.zeros(len(boxes), dtype=int),
    )


def detect_category(model, tokenizer, processor, pil_img, scale, category):
    """One VLM call for one category, returns detections in original frame coords."""
    answer = run_vlm_inference(model, tokenizer, processor, pil_img, CATEGORY_QUERIES[category])
    w, h = pil_img.size
    boxes = rescale_boxes(parse_boxes(answer, w, h), scale)
    return boxes_to_sv_detections(boxes)
