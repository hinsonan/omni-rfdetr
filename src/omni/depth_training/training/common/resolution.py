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


def native_resolution(variant: str) -> int:
    """Return the native square side length for a Seg variant.

    Args:
        variant: RF-DETR Seg variant name, for example ``"seg-nano"``.

    Returns:
        The native input side in pixels.

    Raises:
        KeyError: If the variant has no recorded native resolution.
    """
    return NATIVE_RESOLUTION[variant]
