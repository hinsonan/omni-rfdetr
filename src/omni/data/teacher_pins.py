"""Pinned identity of the DA3 teacher, importable without torch.

The depth trainer and its dry-run path need the teacher revision to name a cache
entry, but loading :mod:`omni.data.teacher` would import torch and DA3. Keeping the
pins in their own module lets the cache key be computed from a torch-free process.

Changing any value here invalidates every cached teacher map, which is the intended
behaviour: a label produced by another revision is not interchangeable.
"""

from __future__ import annotations

TEACHER = "depth-anything/DA3MONO-LARGE"
MODEL_REVISION = "f465978e618db8cc79c83b8bbf24964857db1875"
CODE_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
INSTALL_SOURCE = f"git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@{CODE_REVISION}"
