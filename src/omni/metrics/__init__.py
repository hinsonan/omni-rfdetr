"""torchmetrics wrappers for depth diagnostics and detection mAP.

These run in the synchronous validation pass on CPU-side values, so they add no
GPU memory. Importing this package does not import torchmetrics; only the
functions that score data do.
"""
