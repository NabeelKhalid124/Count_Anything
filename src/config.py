# All the knobs live here. Edit this file or override some of them
# with the CLI flags in main.py.

import cv2

# path to the locate_anything checkpoint (local folder or HF repo id)
MODEL_ID = "path/to/locate_anything"

# longest image edge fed to the VLM. bigger = better boxes but slower
MAX_SIZE = 1024

# what to count. key = display name, value = the text query we send to the model
# ("Locate all {query} in the image."). Anything the VLM understands works,
# even stuff like "red car" or "person wearing helmet".
CATEGORY_QUERIES = {
    "car": "car",
    "bike": "bike",
    # "truck": "truck",
    # "person": "person",
}

# BGR colors for boxes + the count panel
CATEGORY_COLORS_BGR = {
    "car": (0, 255, 255),   # yellow
    "bike": (255, 0, 0),    # blue
}

CATEGORIES = list(CATEGORY_QUERIES.keys())

# horizontal counting line, pixels from the top of the frame
LINE_Y_PX = 700

# counter tuning
MIN_CONFIRM_FRAMES = 3    # track must survive this many frames before it can count
REENTRY_IOU_THRESH = 0.30 # overlap with an old counted box -> same object came back, don't recount

BYTETRACK_KWARGS = dict(
    track_activation_threshold=0.25,
    lost_track_buffer=30,
    minimum_consecutive_frames=1,
    frame_rate=30.0,
)

GENERATE_KWARGS = dict(
    max_new_tokens=2048,
    use_cache=True,
    generation_mode="hybrid",
    temperature=0.2,
    do_sample=True,
    top_p=0.9,
    repetition_penalty=1.1,
    verbose=False,
)

# overlay fonts/sizes
PANEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_FONT_SCALE = 0.85
PANEL_FONT_THICK = 2
PANEL_LINE_H = 34
PANEL_PAD = 12
PANEL_WIDTH = 420

BOX_FONT_SCALE = 0.65
BOX_FONT_THICK = 2
