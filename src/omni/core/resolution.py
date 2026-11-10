"""Native square input resolution for each RF-DETR Seg variant.

Hardware (device, precision, variant) is not part of a recipe because it never
changes the numerical objective; the variant only fixes the input grid.
"""

from __future__ import annotations

NATIVE_RESOLUTION = {
    "seg-nano": 312,
    "seg-small": 384,
    "seg-medium": 432,
    "seg-large": 504,
    "seg-xlarge": 624,
    "seg-2xlarge": 768,
}


