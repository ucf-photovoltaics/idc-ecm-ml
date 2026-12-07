"""DINOv2 helpers shared by dino_teach_pristine.py and dino_exposed.py.

What this does, in plain words
------------------------------
DINOv2 small (pretrained by Meta, frozen: nothing here is trained) describes every 14 x 14-pixel
square of a picture with 384 numbers.  Sensors are enlarged to SCALE x the exposed-scan size, so
one square is about 0.07 mm and a finger (200 um) is about three squares wide.  Big pictures are
processed in overlapping tiles, and only the middle of each tile is kept, so there are no seams.
The first run downloads the model (about 85 MB) into build/torch/ (TORCH_HOME); later runs reuse it.
"""
import cv2
import numpy as np

from make_tensors import FULL_SIZE

SCALE = 2.0                       # relative to the exposed scans (one square = about 0.07 mm)
PATCH = 14
TILE, KEEP_MARGIN = 37, 3         # tile = 37 x 37 squares (518 px); 3 squares at each tile edge are discarded
BOARD_TYPES = (1, 4, 7, 10)
TEMPLATE = "data/raw/imgscans_pristine/03_{t:02d}_0246_000.jpg"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])   # DINOv2's colour scaling


class DINOv2:
    """Frozen DINOv2 small: RGB picture (sides multiples of 14) -> 384 numbers per 14 x 14 square.

    name: "dinov2_vits14" (the original) or "dinov2_vits14_reg" (with "registers": 4 extra scratch
    tokens Meta added so the model stops leaving blotchy artefacts in some squares' numbers).
    """

    def __init__(self, name="dinov2_vits14"):
        import torch
        self.torch = torch
        self.name = name
        torch.set_grad_enabled(False)
        self.model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True).eval()

    def tile(self, rgb):
        x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        x = self.torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
        tokens = self.model.forward_features(x)["x_norm_patchtokens"][0]
        return tokens.reshape(rgb.shape[0] // PATCH, rgb.shape[1] // PATCH, -1).numpy()


def starts(n):
    """Where tiles start along one side of n squares, so the kept middles cover every square once."""
    if n <= TILE:
        return [0]
    step = TILE - 2 * KEEP_MARGIN
    s = list(range(0, n - TILE, step))
    return s + [n - TILE]


def describe(model, rgb):
    """384 numbers for every square of a big picture, using overlapping tiles."""
    rows, cols = rgb.shape[0] // PATCH, rgb.shape[1] // PATCH
    out = None
    for r0 in starts(rows):
        for c0 in starts(cols):
            r1, c1 = min(r0 + TILE, rows), min(c0 + TILE, cols)
            f = model.tile(rgb[r0 * PATCH:r1 * PATCH, c0 * PATCH:c1 * PATCH])
            if out is None:
                out = np.zeros((rows, cols, f.shape[-1]), np.float32)
            # keep the middle of the tile; keep the outer edge only where the tile touches the picture edge
            kr0 = 0 if r0 == 0 else KEEP_MARGIN
            kc0 = 0 if c0 == 0 else KEEP_MARGIN
            kr1 = (r1 - r0) if r1 == rows else (r1 - r0) - KEEP_MARGIN
            kc1 = (c1 - c0) if c1 == cols else (c1 - c0) - KEEP_MARGIN
            out[r0 + kr0:r0 + kr1, c0 + kc0:c0 + kc1] = f[kr0:kr1, kc0:kc1]
    return out


def work_picture(bgr, sensor):
    """Colour crop -> RGB at SCALE x the exposed-scan size, sides rounded to whole squares."""
    w, h = FULL_SIZE[sensor]
    size = (round(w * SCALE / PATCH) * PATCH, round(h * SCALE / PATCH) * PATCH)
    interp = cv2.INTER_CUBIC if size[0] > bgr.shape[1] else cv2.INTER_AREA
    return cv2.cvtColor(cv2.resize(bgr, size, interpolation=interp), cv2.COLOR_BGR2RGB)
