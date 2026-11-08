"""Teacher-gap gate tables and the literature context printed with every report.

Gates apply to the paired subset; ``REPORTED`` metrics are shown but never gate.
"""

from __future__ import annotations

#: Floor for the teacher denominator so a near-zero metric cannot blow up the gap.
MIN_TEACHER_MAGNITUDE = 1e-8

GATES = {
    "abs_rel": {"direction": "lower", "allowance": 0.15},
    "delta1": {"direction": "higher", "allowance": 0.02},
    "pair_accuracy": {"direction": "higher", "allowance": 0.02},
}
REPORTED = {
    "sq_rel": {"direction": "lower", "allowance": 0.20},
    "rmse": {"direction": "lower", "allowance": 0.15},
    "rmse_log": {"direction": "lower", "allowance": 0.15},
    "log10": {"direction": "lower", "allowance": 0.15},
    "delta2": {"direction": "higher", "allowance": 0.01},
    "delta3": {"direction": "higher", "allowance": 0.005},
}
DENSE_METRICS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "delta1", "delta2", "delta3")

LITERATURE = {
    "depth_anything_v2": {
        "citation": "Yang et al., Depth Anything V2, arXiv:2406.09414",
        "note": "Author-protocol DA-2K accuracy is in the mid-to-high 90s; it is not an Omni number.",
    },
    "depth_anything_v3": {
        "citation": "Lin et al., Depth Anything 3, arXiv:2511.10647",
        "teacher": "depth-anything/DA3MONO-LARGE",
        "note": "DA3 predicts depth; Omni stores the reciprocal and evaluates inverse depth.",
    },
    "comparable": False,
}



