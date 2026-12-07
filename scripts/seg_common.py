"""Settings shared by the segmentation steps (seg_rule.py, dino_teach_pristine.py, dino_exposed.py).

What this is, in plain words
----------------------------
Every sensor picture is cut from its scan IN COLOUR (crop_sensors.py) and shrunk to a fixed
size per sensor, so every picture of, say, U1 has the same pixel grid:

  * RULE_SCALE (70%): the colour rule (seg_rule.py) works here. One finger plus one gap
    (400 um) is about 28 pixels, so a 200 um finger is about 14 pixels wide.
  * DINO_SCALE (35%): DINOv2 works here, in 14 x 14 pixel squares ("patches"), so one
    square is about 0.4 mm: one finger plus one gap.

Classes of the class map (the same four as the PI's DINOv2 example, plus "outside"):
  0 substrate        clean board in a gap
  1 clean finger     metal that looks like the pristine template
  2 deposit in gap   anything in a gap that does not look like clean board (dendrites, crust)
  3 corroded finger  metal that no longer looks like clean metal
  4 outside          not inside the interdigitated part of the comb (not counted)
"""
import cv2

from make_tensors import FULL_SIZE

RULE_SCALE = 0.70
DINO_SCALE = 0.35
PATCH = 14                       # DINOv2 square size, in pixels at DINO_SCALE

CLASS_NAMES = ["substrate", "clean finger", "deposit in gap", "corroded finger", "outside"]
CLASS_COLOURS = ["#f0b432", "#282828", "#e600e6", "#00bef0", "#808080"]   # as in the professor's figure:
                                                                            # substrate yellow, clean finger black
SUBSTRATE, FINGER, DEPOSIT, CORRODED, OUTSIDE = range(5)


def rule_size(sensor):
    """(width, height) of every picture of this sensor for the colour rule."""
    w, h = FULL_SIZE[sensor]
    return round(w * RULE_SCALE), round(h * RULE_SCALE)


def dino_size(sensor):
    """(width, height) for DINOv2: whole multiples of PATCH, so the picture splits into whole squares."""
    w, h = FULL_SIZE[sensor]
    return (max(PATCH, round(w * DINO_SCALE / PATCH) * PATCH),
            max(PATCH, round(h * DINO_SCALE / PATCH) * PATCH))


def shrink(bgr_crop, size):
    """Colour crop -> picture of exactly `size` = (width, height), averaging pixels (no aliasing)."""
    return cv2.resize(bgr_crop, size, interpolation=cv2.INTER_AREA)


def picture_id(board_id, sensor):
    """Name of one exposed sensor picture, e.g. 03_07_0136_U4."""
    return f"{board_id}_{sensor}"


def template_id(board_type, sensor):
    """Name of one pristine template picture, e.g. pristine_type01_U1."""
    return f"pristine_type{board_type:02d}_{sensor}"
