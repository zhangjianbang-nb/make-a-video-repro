"""Global constants for the toy Make-A-Video reproduction.

The paper works at 1024x256 resolution with ~10B parameters and billions of
image/video pairs.  This reproduction keeps the *mechanism* and shrinks every
axis: 32x32 pixel-space images/videos, a few million parameters, procedurally
generated shapes instead of web data.  See README for the scale disclosure.
"""

IMAGE_SIZE = 32
VIDEO_FRAMES = 8
RENDER_SCALE = 4

# Palette used both to render data and to segment generated frames for metrics.
COLORS = [
    ("red", (220, 50, 50)),
    ("green", (50, 180, 70)),
    ("blue", (60, 90, 220)),
    ("yellow", (235, 200, 50)),
    ("purple", (150, 70, 200)),
    ("cyan", (50, 190, 200)),
]
SHAPES = ["circle", "square", "triangle"]
BG = (245, 245, 245)

# Diffusion
NUM_TIMESTEPS = 1000
DDIM_STEPS = 50
GUIDANCE_SCALE = 3.0
CFG_DROPOUT = 0.1

# Model
BASE_CHANNELS = 64
CHANNEL_MULT = (1, 2, 2)
NUM_RES_BLOCKS = 2
ATTN_RESOLUTIONS = (16, 8)
TEXT_DIM = 64
TEXT_LAYERS = 2
TEXT_HEADS = 4
MAX_TEXT_LEN = 6
TIME_EMB_DIM = 256
