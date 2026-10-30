"""Dataset generation for depth training: download, pseudo-labels and collections.

Import the public entry points from their modules:

- ``download``: source selections, archive/range fetching and manifests
- ``benchmarks``: NYUv2 and KITTI held-out benchmark preparation
- ``labels``: resumable DA3MONO-LARGE pseudo-label generation
- ``collection``: immutable train/val collection indexes
- ``api``: Python functions that mirror the CLI
- ``cli``: the ``omni data`` command

Importing this package does not import torch or model code.
"""
