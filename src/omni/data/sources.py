"""Official dataset sources, licences, selection profiles and the raw-source catalog.

The catalog lives beside the raw bytes so a fetch can prove what it already
holds without trusting directory listings or receipts alone.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omni.core.paths import raw_dir
from omni.core.storage import atomic_json, utc_now

#: Serializes concurrent updates to per-dataset ``raw/.../catalog.json`` files.
_CATALOG_LOCK = threading.Lock()

#: Partition names every published dataset uses.
TRAIN = "train"
VALID = "valid"
TEST = "test"
SPLITS = (TRAIN, VALID, TEST)
GB = 1_000_000_000
COCO_HOST = "https://s3.amazonaws.com/images.cocodataset.org"


@dataclass(frozen=True)
class Source:
    """An official archive or metadata file, with published integrity when known.

    ``size`` is in bytes and ``filename`` is the local name, which may differ
    from the URL basename (for example the DIODE validation archive).
    """

    url: str
    filename: str
    size: int | None = None
    md5: str | None = None
    sha256: str | None = None


COCO = Source(
    f"{COCO_HOST}/annotations/annotations_trainval2017.zip",
    "annotations_trainval2017.zip",
    252907541,
    md5="f4bbac642086de4f52a3fdda2de5fa2c",
)
DA2K = Source(
    "https://huggingface.co/datasets/depth-anything/DA-2K/resolve/528f83c26f02a6a7a11c5a036dfc9ee19907ebd9/DA-2K.zip",
    "DA-2K.zip",
    681035686,
    sha256="ff0e48e7cc53273efd1312610e51f1ec87bea0b8a22daf37125fd81246592b81",
)
DIODE = Source(
    "https://diode-dataset.s3.amazonaws.com/val.tar.gz",
    "diode-val.tar.gz",
    2774625282,
    md5="5c895d09201b88973c8fe4552a67dd85",
)
DIODE_INDEX = Source(
    "https://raw.githubusercontent.com/diode-dataset/diode-devkit/"
    "8b1765b7d801a5f5e2877c434ffe164e62ce8c90/diode_meta.json",
    "diode_meta.json",
    811851,
)
NYUV2 = Source(
    "https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat",
    "nyu_depth_v2_labeled.mat",
    2972037809,
)
NYUV2_SPLIT = Source(
    "https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat",
    "nyuv2_splits.mat",
    2626,
    sha256="6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee",
)
KITTI_IMPROVED_INDEX = Source(
    "https://raw.githubusercontent.com/nianticlabs/monodepth2/"
    "b017a8164fae339b0ce01f3a9e5048104d5abd0e/splits/eigen_benchmark/test_files.txt",
    "kitti_eigen_benchmark_652_test_files.txt",
    28471,
    sha256="d56e5e509e6960a01fb93795f85028ac6e4a82ad40e64b6e968988e4db95b9be",
)
OPENIMAGES_HOST = "https://open-images-dataset.s3.amazonaws.com"
OPENIMAGES_IMAGES = Source(
    "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
    "openimages-v7-train-images.csv",
)
OPENIMAGES_BOXES = Source(
    "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "oidv6-train-annotations-bbox.csv",
)
OPENIMAGES_CLASSES = Source(
    "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "oidv7-class-descriptions-boxable.csv",
)
HYPERSIM_SPLIT = Source(
    "https://raw.githubusercontent.com/apple/ml-hypersim/main/evermotion_dataset/analysis/"
    "metadata_images_split_scene_v1.csv",
    "metadata_images_split_scene_v1.csv",
)
HYPERSIM_HOST = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes"
MAPILLARY_API = "https://graph.mapillary.com"
MAPILLARY_SOURCE = Source(MAPILLARY_API, "mapillary-v4-query.json")
TRANS10K_SOURCE = Source(
    "https://huggingface.co/datasets/rdyzakya/Trans10K-v2/resolve/main/README.md",
    "trans10k-v2-index.json",
)
BLENDEDMVS_INDEX = Source(
    "https://raw.githubusercontent.com/YoYo000/BlendedMVS/master/training_list.txt",
    "blendedmvs-training-list.txt",
)
OPENAERIALMAP_API = "https://api.openaerialmap.org/meta"
OPENAERIALMAP_SOURCE = Source(OPENAERIALMAP_API, "openaerialmap-meta.json")
SUIM_SOURCE = Source(
    "https://huggingface.co/datasets/SatwikKambham/suim/resolve/main/README.md",
    "suim-index.json",
)
TARTANAIR_HOST = "https://tartanair.blob.core.windows.net/tartanair-release1"
TARTANAIR_SOURCE = Source(TARTANAIR_HOST, "tartanair-index.json")


@dataclass(frozen=True)
class DatasetSpec:
    """A supported dataset, its official sources and its usage terms.

    ``version`` is a year, a pinned git revision or a prepared-target label,
    whichever identifies the data this project consumes.
    """

    version: str
    terms: str
    license_note: str
    sources: Mapping[str, Source]
    range_primary: bool = False
    download_note: str | None = None
    raw_version: str | None = None


# Adding a dataset means: a ``DatasetSpec`` here, a fetcher in ``fetch.FETCHERS``,
# and (optionally) an entry in ``PROFILES``.
DATASETS: dict[str, DatasetSpec] = {
    "coco": DatasetSpec(
        version="2017",
        terms="https://cocodataset.org/#termsofuse",
        license_note="Annotations CC BY 4.0; images retain their own source terms.",
        sources={"val": COCO, "train": COCO},
        raw_version="2017",
    ),
    "lvis": DatasetSpec(
        version="v1",
        terms="https://www.lvisdataset.org/?p=dataset",
        license_note="Annotations CC BY 4.0; images reuse COCO sources and their terms.",
        raw_version="v1",
        sources={
            split: Source(
                f"https://dl.fbaipublicfiles.com/LVIS/lvis_v1_{split}.json.zip",
                f"lvis_v1_{split}.json.zip",
                64026968 if split == "val" else None,
            )
            for split in ("val", "train")
        },
    ),
    "da2k": DatasetSpec(
        version="528f83c26f02a6a7a11c5a036dfc9ee19907ebd9",
        terms="https://huggingface.co/datasets/depth-anything/DA-2K",
        license_note="Official dataset card: Apache-2.0. Evaluation-only project policy.",
        sources={"test": DA2K},
        raw_version="528f83c",
    ),
    "diode": DatasetSpec(
        version="2019-depth",
        terms="https://diode-dataset.org/",
        license_note="Official dataset: MIT. Validation is evaluation-only project policy.",
        sources={"val": DIODE},
        raw_version="2019-depth",
    ),
    "nyuv2": DatasetSpec(
        version="labeled-1449-test-654",
        terms="https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html",
        license_note="Original NYUv2 source terms apply; evaluation-only project policy, no mirror relicensing.",
        sources={"test": NYUV2},
        raw_version="test-654",
        range_primary=True,
        download_note="The 2.97 GB labeled HDF5 file is read by HTTP ranges; only selected RGB/depth arrays "
        "are saved. Small official split metadata is also downloaded. No whole-file fallback.",
    ),
    "kitti": DatasetSpec(
        version="eigen-benchmark-652-improved-b017a816",
        terms="https://www.cvlibs.net/datasets/kitti/",
        license_note="KITTI CC BY-NC-SA 3.0; split metadata from Monodepth2. Evaluation-only project policy.",
        sources={"eigen_benchmark": KITTI_IMPROVED_INDEX},
        raw_version="eigen-b017a816",
        download_note="Primary source is the split list only; improved GT uses HTTP ZIP ranges. "
        "eigen_benchmark uses official accumulated-LiDAR PNGs, not raw reprojection. No whole-drive fallback.",
    ),
    "openimages": DatasetSpec(
        version="v7",
        terms="https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
        license_note="Per-image CC licences are recorded on every sample and aggregated in the manifest; "
        "this project does not filter on them. Boxable annotations are fetched alongside the RGB images.",
        sources={"train": OPENIMAGES_IMAGES},
        raw_version="v7",
        download_note="The image list, box and class-name CSVs are whole-file downloads; RGB images are "
        "per-image requests. Boxes are subset to the selected images, never stored whole.",
    ),
    "hypersim": DatasetSpec(
        version="v1",
        terms="https://github.com/apple/ml-hypersim",
        license_note="CC BY-SA 3.0 (Apple Inc. and Hypersim authors).",
        sources={"train": HYPERSIM_SPLIT},
        raw_version="v1",
        download_note="Scene-capped selection from metadata_images_split_scene_v1.csv; downloads only "
        "selected scene ZIPs or pre-indexed frame URLs in parallel.",
    ),
    "mapillary": DatasetSpec(
        version="v4",
        terms="https://www.mapillary.com/terms",
        license_note="CC BY-SA 4.0 (Mapillary contributors).",
        sources={"train": MAPILLARY_SOURCE},
        raw_version="v4",
        download_note="Sequence-capped street-level imagery via Mapillary Graph API v4 "
        "(requires MAPILLARY_ACCESS_TOKEN or a local index manifest).",
    ),
    "trans10k": DatasetSpec(
        version="v2",
        terms="https://github.com/xieenze/Segment_Transparent_Objects",
        license_note="Apache-2.0 for academic use; contact authors for commercial use.",
        sources={"train": TRANS10K_SOURCE},
        raw_version="v2",
        download_note="Transparent and reflective real-world object imagery; downloads via Hugging Face "
        "Hub shards or a local index manifest.",
    ),
    "blendedmvs": DatasetSpec(
        version="v1",
        terms="https://github.com/YoYo000/BlendedMVS",
        license_note="CC BY 4.0 (BlendedMVS / BlendedMVG authors).",
        sources={"train": BLENDEDMVS_INDEX},
        raw_version="v1",
        download_note="Scene-capped architecture and object views; downloads selected scene archives or "
        "indexed RGB URLs in parallel.",
    ),
    "openaerialmap": DatasetSpec(
        version="v1",
        terms="https://openaerialmap.org/legal/",
        license_note="Filtered to CC BY 4.0 and CC BY-SA 4.0 scenes (Open Imagery Network contributors).",
        sources={"train": OPENAERIALMAP_SOURCE},
        raw_version="v1",
        download_note="Queries the OpenAerialMap catalog API, keeps permissive CC BY/CC BY-SA scenes, "
        "and downloads RGB thumbnails/imagery in parallel.",
    ),
    "suim": DatasetSpec(
        version="v1",
        terms="https://irvlab.cs.umn.edu/resources/suim-dataset",
        license_note="Code MIT; verify upstream underwater image terms before commercial redistribution.",
        sources={"train": SUIM_SOURCE},
        raw_version="v1",
        download_note="Underwater RGB imagery; downloads via Hugging Face Hub or a local index manifest.",
    ),
    "tartanair": DatasetSpec(
        version="v2",
        terms="https://tartanair.org/",
        license_note="CC BY 4.0 (Carnegie Mellon University AirLab).",
        sources={"train": TARTANAIR_SOURCE},
        raw_version="v2",
        download_note="Trajectory-capped synthetic RGB imagery; downloads selected trajectory archives "
        "or indexed frame URLs in parallel.",
    ),
}
#: Named image-count presets, in images per dataset.
PROFILES: dict[str, dict[str, int]] = {
    "smoke": {"coco": 100, "lvis": 200, "da2k": 50, "diode": 40},
    "depth-smoke": {"da2k": 50, "diode": 40, "nyuv2": 20, "kitti": 5},
    "depth-real": {"openimages": 25000},
    "depth-100k": {
        "openimages": 45000,
        "mapillary": 20000,
        "hypersim": 12000,
        "trans10k": 10000,
        "blendedmvs": 5000,
        "openaerialmap": 5000,
        "suim": 2000,
        "tartanair": 1000,
    },
}


def source_reference(dataset: str) -> dict[str, Any]:
    """Describe the official reference, terms and download sources for one dataset.

    Args:
        dataset: Dataset key from :data:`DATASETS`.

    Returns:
        Mapping with ``name``, ``version``, ``terms``, ``license_note`` and
        ``source_urls``; an unknown key returns a minimal name-only record.
    """
    spec = DATASETS.get(dataset)
    if spec is None:
        return {"name": dataset, "version": None, "terms": None, "license_note": None, "source_urls": []}
    return {
        "name": dataset,
        "version": spec.version,
        "terms": spec.terms,
        "license_note": spec.license_note,
        "source_urls": sorted({source.url for source in spec.sources.values()}),
    }


def raw_location(dataset: str) -> tuple[str, str]:
    """Return a dataset's short raw version and relative raw prefix.

    Args:
        dataset: Dataset name such as ``openimages``.

    Returns:
        A tuple of the short raw version and the ``raw/<dataset>/<version>``
        prefix used for every downloaded file.
    """
    spec = DATASETS[dataset]
    version = spec.raw_version or spec.version
    return version, f"raw/{dataset}/{version}"


def record_source(root: Path, dataset: str, version: str, record: dict[str, Any]) -> None:
    """Add or refresh one source record in a raw dataset catalog.

    Records are keyed by filename, so fetching the same source twice updates one
    entry instead of appending a duplicate.

    Args:
        root: Data root holding the ``raw/`` layer.
        dataset: Dataset name such as ``openimages``.
        version: Short raw version such as ``v7``.
        record: Source receipt fields, including ``url``, ``bytes``, ``sha256``,
            ``path`` and ``status``.

    Raises:
        ValueError: If the record names neither a filename nor a path.
    """
    filename = _source_filename(record)
    with _CATALOG_LOCK:
        catalog = read_catalog(root, dataset, version)
        previous = catalog["sources"].get(filename, {})
        created = previous.get("created_utc") or record.get("created_utc") or utc_now()
        catalog["sources"][filename] = {
            **record,
            "status": record.get("status", "complete"),
            "created_utc": created,
        }
        atomic_json(_catalog_path(root, dataset, version), catalog)


def read_catalog(root: Path, dataset: str, version: str) -> dict[str, Any]:
    """Read one raw dataset catalog, returning an empty schema-1 catalog if absent.

    Args:
        root: Data root holding the ``raw/`` layer.
        dataset: Dataset name such as ``openimages``.
        version: Short raw version such as ``v7``.

    Returns:
        The parsed catalog document.

    Raises:
        ValueError: If an existing catalog is not schema 1 or names another
            dataset/version.
    """
    path = _catalog_path(root, dataset, version)
    if not path.is_file():
        return {"schema": 1, "dataset": dataset, "version": version, "sources": {}}
    catalog: dict[str, Any] = json.loads(path.read_text())
    if catalog.get("schema") != 1:
        raise ValueError(f"Unsupported raw catalog schema: {path}")
    if catalog.get("dataset") != dataset or catalog.get("version") != version:
        raise ValueError(f"Raw catalog belongs to another dataset version: {path}")
    return catalog


def _catalog_path(root: Path, dataset: str, version: str) -> Path:
    """Return the catalog file for one raw dataset version."""
    return raw_dir(root, dataset, version) / "catalog.json"


def _source_filename(record: dict[str, Any]) -> str:
    """Return the catalog key for a raw source record.

    Args:
        record: Source receipt with a ``filename`` or ``path``.

    Returns:
        The explicit filename, or the basename of ``path``.

    Raises:
        ValueError: If neither key holds a non-empty string.
    """
    filename = record.get("filename")
    if isinstance(filename, str) and filename:
        return filename
    path = record.get("path")
    if isinstance(path, str) and path:
        return Path(path).name
    raise ValueError("A source record needs a 'filename' or 'path'.")
