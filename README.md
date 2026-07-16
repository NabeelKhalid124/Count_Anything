# 🎯 Locate-Anything Video Object Counter

**Zero-Shot, Open-Vocabulary Object Detection, Tracking & Counting in Videos — powered by a Vision-Language Model (VLM) + ByteTrack**

Count *anything* in a video — cars, bikes, trucks, people, faces, animals — **without training a single model**. Just type a text prompt (e.g. `"red car"`, `"two-wheeler"`, `"person"`) and this pipeline detects it with a grounding Vision-Language Model, tracks it across frames with **ByteTrack**, and counts each unique object **exactly once** as it crosses a virtual counting line.

> Perfect for **traffic analysis**, **vehicle counting**, **people counting**, **retail footfall analytics**, **smart city monitoring**, and any **video analytics** task where you don't have a trained detector for your target class.

---

## ✨ Key Features

- 🔍 **Zero-shot / open-vocabulary detection** — no YOLO training, no datasets, no labels. Detect any object describable in natural language using a Vision-Language Model (VLM).
- 🛰️ **Multi-object tracking with ByteTrack** — robust tracker-ID assignment across frames via the `trackers` + `supervision` ecosystem.
- 🧮 **Count-once logic (no double counting)** — each physical object is counted exactly once with:
  - track confirmation (`MIN_CONFIRM_FRAMES`) to reject flicker detections
  - directional **line-crossing counting** (top → bottom over a virtual line)
  - **ghost-box re-entry suppression** (IoU matching) so re-acquired tracker IDs never inflate counts
- 🎨 **Rich video annotations** — per-category colored bounding boxes, tracker IDs, `[COUNTED]` highlights, a dashed counting line, and a live semi-transparent stats panel (per-class totals, grand total, FPS, frame index).
- 🗂️ **Multi-category counting in one pass** — count `car`, `bike`, `truck` (or anything else) simultaneously with independent trackers and counters per class.
- ⚡ **GPU-optimized inference** — fp16, FlashAttention-2 (with automatic SDPA fallback), TF32 matmul, CUDA cache management.
- 💾 **Annotated MP4 export** + clean terminal progress bar and final summary table.

---

## 🖼️ How It Works (Pipeline)

```
Video frame ──► Resize (max 1024px) ──► VLM grounding query:
                                        "Locate all {category} in the image."
                                              │
                              <box><x1><y1><x2><y2></box> tags
                                              │
                     Parse & rescale to original frame coordinates
                                              │
                                ByteTrack multi-object tracking
                                              │
                    OnceCounter: confirm ► line-cross ► de-dupe ► count
                                              │
                 Annotated frame (boxes, IDs, count line, stats panel)
```

1. **Detect** — each frame is sent to the Locate-Anything VLM with a natural-language grounding prompt per category. The model returns normalized `<box>` coordinates which are parsed with regex and rescaled to pixel space.
2. **Track** — detections are converted to `supervision.Detections` and fed to a per-category **ByteTrackTracker**, which assigns stable tracker IDs.
3. **Count** — the `OnceCounter` counts a track only when: it has survived ≥ N frames, its centroid crosses the counting line top-to-bottom, its ID was never counted before, **and** its box doesn't overlap a previously counted "ghost" box (re-entry suppression).
4. **Annotate & export** — boxes, labels, counting line and a live totals panel are drawn and written to the output video.

---

## 📁 Project Structure

```
locate-anything-counter/
├── main.py                  # CLI entry point (argparse)
├── requirements.txt         # Pinned dependencies
├── README.md
├── .gitignore
└── src/
    ├── __init__.py
    ├── config.py            # All settings: model path, categories, line-Y, colors
    ├── model.py             # VLM loading (fp16, FlashAttention-2 / SDPA)
    ├── detection.py         # VLM inference, <box> parsing, sv.Detections
    ├── counter.py           # OnceCounter: line-crossing + re-entry suppression
    ├── pipeline.py          # Per-frame detect → track → count → annotate
    ├── visualization.py     # Boxes, counting line, live stats panel (OpenCV)
    ├── video_io.py          # VideoCapture / VideoWriter helpers
    └── reporting.py         # Terminal progress bar & final summary
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/locate-anything-counter.git
cd locate-anything-counter

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Optional but recommended (faster GPU inference):
pip install flash-attn --no-build-isolation
```

### 2. Point to your VLM weights

Edit `src/config.py`:

```python
MODEL_ID = "path/to/locate_anything"   # local dir or HuggingFace repo id
```

### 3. Choose what to count

```python
CATEGORY_QUERIES = {
    "car":  "car",
    "bike": "bike",
    # "person": "person",
    # "red car": "red car",        # attribute-level prompts work too!
}

CATEGORY_COLORS_BGR = {
    "car":  (0, 255, 255),
    "bike": (255, 0, 0),
}
```

### 4. Run

```bash
python main.py --input traffic.mp4 --output annotated.mp4 --line-y 700
```

| Flag | Description | Default |
|------|-------------|---------|
| `--input, -i` | Input video path (mp4 / ts / avi / RTSP) | *required* |
| `--output, -o` | Save annotated output video | `None` |
| `--model, -m` | VLM path / HF repo id | `config.MODEL_ID` |
| `--line-y` | Counting line Y position (pixels from top) | `700` |

### Example terminal output

```
[████████████████░░░░░░░░] 412/900  1.8 fps  2.1 avg  |  car:37  bike:12

======================================================
FINAL DETECTION SUMMARY  (each object counted once)
======================================================
  Car                 :    81
  Bike                :    26
  ───────────────────────────
  TOTAL               :   107
======================================================
```

---

## ⚙️ Configuration Reference (`src/config.py`)

| Setting | Purpose | Default |
|---------|---------|---------|
| `MAX_SIZE` | Longest image edge fed to the VLM | `1024` |
| `LINE_Y_PX` | Counting line pixel Y position | `700` |
| `MIN_CONFIRM_FRAMES` | Frames a track must survive before counting | `3` |
| `REENTRY_IOU_THRESH` | IoU vs. ghost boxes → treat as re-entry | `0.30` |
| `BYTETRACK_KWARGS` | ByteTrack activation threshold, lost buffer, FPS | see file |
| `GENERATE_KWARGS` | VLM decoding (temperature, top-p, max tokens…) | see file |

**Tuning tips**

- Missed fast objects → lower `MIN_CONFIRM_FRAMES` or raise `lost_track_buffer`.
- Double counting → raise `REENTRY_IOU_THRESH` sensitivity (lower value = stricter) or `MIN_CONFIRM_FRAMES`.
- Slow inference → reduce `MAX_SIZE` or number of categories (one VLM call per category per frame).

---

## 🧰 Tech Stack

| Component | Library |
|-----------|---------|
| Zero-shot grounding detection | Locate-Anything VLM via 🤗 `transformers` |
| Multi-object tracking | **ByteTrack** (`trackers`, `bytetracker`) |
| Detection utilities | `supervision` (Roboflow) |
| Video I/O & drawing | `OpenCV` |
| Inference runtime | `PyTorch` (fp16, CUDA, FlashAttention-2) |

---

## 📋 Requirements

- Python 3.10+
- NVIDIA GPU with CUDA (fp16 inference; ≥ 12 GB VRAM recommended)
- The Locate-Anything VLM checkpoint (local folder or HuggingFace repo)

---

## 🗺️ Roadmap

- [ ] Bidirectional counting (up/down lanes)
- [ ] Polygon zone counting (region-of-interest analytics)
- [ ] Frame-skipping / batched inference for real-time throughput
- [ ] CSV / JSON export of per-object crossing events
- [ ] RTSP live-stream dashboard

---

## 🤝 Contributing

Contributions, issues and feature requests are welcome! Feel free to open an issue or submit a pull request.

## 📄 License

Released under the MIT License — see [LICENSE](LICENSE).

---

**Keywords:** object counting · vehicle counting · people counting · zero-shot object detection · open-vocabulary detection · vision language model · VLM · visual grounding · ByteTrack · multi-object tracking · MOT · line crossing counter · traffic analysis · video analytics · smart city · supervision · transformers · PyTorch · OpenCV · CCTV analytics · real-time detection
