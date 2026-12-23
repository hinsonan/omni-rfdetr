"""Dataset construction: sources, transfer, fetching, pseudo-labels and collections.

Public entry points are exposed lazily so importing this package never pulls in
torch, OpenCV, h5py or scipy.
"""

from __future__ import annotations

import importlib
from typing import Any

#: Public name -> module that defines it. Keep in sync with ``__all__``.
_LAZY_EXPORTS = {
    "CollectionConfig": "depth.collection",
    "DatasetSpec": "sources",
    "FetchConfig": "fetch",
    "FetchJob": "subset",
    "LabelConfig": "depth.label_config",
    "Source": "sources",
    # ``fetch`` is both the module name and its public function.
    "fetch": "fetch",
    "generate_labels": "depth.pseudo_labels",
    "prepare_collection": "depth.collection",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"omni.data.{module_name}"), name)


def __dir__() -> list[str]:
    return sorted(__all__)
