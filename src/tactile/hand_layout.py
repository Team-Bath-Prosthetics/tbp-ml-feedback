"""Names for the 20 sensor pads on the hand.

A frame has shape (20, 10, 10): 20 pads, each a 10x10 grid of sensors. This
module says which pad is which, so code can write:

    frames[:, Pad.INDEX_TIP]

instead of frames[:, 2]. 

The layout follows the team's sensor-placement
diagram (palm side of the hand):

- Fingers: TIP is the fingertip segment, MIDDLE the middle segment, BASE the
  segment nearest the palm. PALM is the pad on the palm just below that finger.
- The thumb has two segments (TIP, BASE).
- The pinky has a TIP and MIDDLE pad but no BASE pad.
- THENAR pads are the cluster of three on the fleshy base of the thumb:
  UPPER (nearest the fingers), INNER (towards the centre of the palm) and
  LOWER (nearest the wrist).

Order runs thumb -> pinky, fingertip -> palm, then the thenar cluster.
"""

from enum import IntEnum


class Pad(IntEnum):
    """Index of each pad in the second axis of a (T, 20, 10, 10) recording."""

    THUMB_TIP = 0
    THUMB_BASE = 1

    INDEX_TIP = 2
    INDEX_MIDDLE = 3
    INDEX_BASE = 4
    INDEX_PALM = 5

    MIDDLE_TIP = 6
    MIDDLE_MIDDLE = 7
    MIDDLE_BASE = 8
    MIDDLE_PALM = 9

    RING_TIP = 10
    RING_MIDDLE = 11
    RING_BASE = 12
    RING_PALM = 13

    PINKY_TIP = 14
    PINKY_MIDDLE = 15
    PINKY_PALM = 16

    THENAR_UPPER = 17
    THENAR_INNER = 18
    THENAR_LOWER = 19


NUM_PADS = len(Pad)

# PAD_NAMES[i] is the name of pad i, e.g. for plot labels.
PAD_NAMES = tuple(pad.name for pad in Pad)

# Pads grouped by region, thumb -> pinky then thenar.
REGIONS = {
    "THUMB": (Pad.THUMB_TIP, Pad.THUMB_BASE),
    "INDEX": (Pad.INDEX_TIP, Pad.INDEX_MIDDLE, Pad.INDEX_BASE, Pad.INDEX_PALM),
    "MIDDLE": (Pad.MIDDLE_TIP, Pad.MIDDLE_MIDDLE, Pad.MIDDLE_BASE, Pad.MIDDLE_PALM),
    "RING": (Pad.RING_TIP, Pad.RING_MIDDLE, Pad.RING_BASE, Pad.RING_PALM),
    "PINKY": (Pad.PINKY_TIP, Pad.PINKY_MIDDLE, Pad.PINKY_PALM),
    "THENAR": (Pad.THENAR_UPPER, Pad.THENAR_INNER, Pad.THENAR_LOWER),
}

# Where each pad is drawn in the 2D heatmap used by tactile.viz.
# For plotting only: this is a rough hand shape (palm side, thumb on the left),
# not the physical position of the pads. Each row lists pads left -> right.
# None is an empty cell, so the gaps give the grid its hand shape.
VIZ_GRID = (
    (None,           None,             Pad.INDEX_TIP,    Pad.MIDDLE_TIP,    Pad.RING_TIP,    Pad.PINKY_TIP,    None),
    (None,           None,             Pad.INDEX_MIDDLE, Pad.MIDDLE_MIDDLE, Pad.RING_MIDDLE, Pad.PINKY_MIDDLE, None),
    (Pad.THUMB_TIP,  None,             Pad.INDEX_BASE,   Pad.MIDDLE_BASE,   Pad.RING_BASE,   Pad.PINKY_PALM,   None),
    (Pad.THUMB_BASE, Pad.THENAR_UPPER, Pad.INDEX_PALM,   Pad.MIDDLE_PALM,   Pad.RING_PALM,   None,             None),
    (None,           Pad.THENAR_INNER, Pad.THENAR_LOWER, None,              None,            None,             None),
)

# Hand outline that tactile.viz can draw over the heatmap. It must match VIZ_GRID:
# if you move a pad there, move the outline here too.
# Points are (x, y) in grid cells from the top-left corner of VIZ_GRID, so
# (2, 0) is the top-left corner of the INDEX_TIP pad. y goes down, like the rows.
# Fingertips go slightly above their pad (y < 0) so the outline doesn't cut across it.
HAND_OUTLINE = (
    (1, 5.4), (1, 5), (0, 4),                                   # wrist, up to the thumb
    (0, 2), (0.25, 1.6), (0.75, 1.6), (1, 2), (1, 3), (2, 3),   # thumb, then across to the index finger
    (2, 0), (2.25, -0.4), (2.75, -0.4), (3, 0), (3, 3),         # index finger
    (3, 0), (3.25, -0.4), (3.75, -0.4), (4, 0), (4, 3),         # middle finger
    (4, 0), (4.25, -0.4), (4.75, -0.4), (5, 0), (5, 2),         # ring finger
    (5, 0), (5.25, -0.4), (5.75, -0.4), (6, 0), (6, 3),         # pinky
    (5, 4.6), (5, 5.4), (1, 5.4),                               # side of the palm, back to the wrist
)
