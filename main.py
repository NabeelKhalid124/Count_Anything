"""Count objects in a video with a VLM + ByteTrack.

    python main.py --input traffic.mp4 --output annotated.mp4 --line-y 700
"""

import argparse
import time

import torch

from src import config
from src.model import load_model
from src.pipeline import build_counters, build_trackers, process_frame
from src.reporting import print_final_summary, print_progress
from src.video_io import open_video, open_writer
from src.visualization import draw_count_panel


def parse_args():
    p = argparse.ArgumentParser(description="Zero-shot object counting in videos")
    p.add_argument("--input", "-i", required=True, help="input video (mp4/ts/avi/rtsp)")
    p.add_argument("--output", "-o", default=None, help="save annotated video here")
    p.add_argument("--model", "-m", default=config.MODEL_ID, help="model path or HF repo id")
    p.add_argument("--line-y", type=int, default=config.LINE_Y_PX,
                   help="counting line position, pixels from top")
    return p.parse_args()


def run(video_source, save_path, model_id, line_y):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    tokenizer, processor, model = load_model(model_id)

    cap, src_fps, w, h, total = open_video(video_source)
    print(f"source: {w}x{h} {src_fps:.1f}fps {total} frames")
    print(f"count line at y={line_y}, categories: {', '.join(config.CATEGORIES)}")

    trackers = build_trackers()
    counters = build_counters(line_y)
    writer = open_writer(save_path, src_fps, w, h) if save_path else None

    frame_idx = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        t_frame = time.time()

        frame, totals = process_frame(frame, model, tokenizer, processor,
                                      trackers, counters, line_y)

        fps = 1.0 / max(time.time() - t_frame, 1e-6)
        frame = draw_count_panel(frame, totals, fps, frame_idx)

        if writer:
            writer.write(frame)

        avg_fps = frame_idx / max(time.time() - t0, 1e-6)
        print_progress(frame_idx, total, fps, avg_fps, totals)

    cap.release()
    if writer:
        writer.release()

    print_final_summary(counters, frame_idx)


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.output, args.model, args.line_y)
