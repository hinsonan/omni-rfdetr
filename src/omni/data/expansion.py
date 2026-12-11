"""Scalable parallel fetchers for depth-expansion datasets.

Covers Hypersim, Mapillary, Trans10K, BlendedMVS, OpenAerialMap, SUIM and
TartanAir. Every fetcher writes the same schema-1 selection manifest as COCO
and Open Images, with per-sample provenance (``source_id``, ``group_id``,
``license``, ``license_url``) so downstream staging and HF shard additions need
no dataset-specific logic.
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from omni.core.storage import safe_path
from omni.data.sources import (
    BLENDEDMVS_INDEX,
    DATASETS,
    HYPERSIM_HOST,
    HYPERSIM_SPLIT,
    MAPILLARY_API,
    OPENAERIALMAP_API,
    TARTANAIR_HOST,
    Source,
    raw_location,
    record_source,
)
from omni.data.subset import (
    FetchJob,
    SubsetWriter,
    fetch_archives,
    fetch_images,
    sample_grouped_rows,
)
from omni.data.transfer import HttpClient, download

#: Permissive license identifiers accepted from OpenAerialMap metadata.
PERMISSIVE_OAM_LICENSES = frozenset({"cc-by 4.0", "cc-by-4.0", "cc-by-sa 4.0", "cc-by-sa-4.0"})

#: Default global street-level bounding boxes (west, south, east, north) for Mapillary sampling.
DEFAULT_MAPILLARY_BBOXES: tuple[str, ...] = (
    "-122.45,37.72,-122.38,37.80",  # San Francisco
    "-74.02,40.70,-73.95,40.78",  # New York
    "-0.16,51.49,-0.08,51.54",  # London
    "2.30,48.83,2.39,48.89",  # Paris
    "139.68,35.65,139.78,35.72",  # Tokyo
    "151.18,-33.90,151.24,-33.85",  # Sydney
)


def fetch_hypersim(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch scene-capped Hypersim RGB frames via parallel scene ZIPs or an index file.

    Args:
        job: Selection parameters; ``max_per_group`` caps frames per scene (default 25).
        writer: Manifest writer for this selection.
    """
    index_path = job.option("index")
    if index_path:
        _fetch_indexed(
            job,
            writer,
            index_path=index_path,
            default_license="CC-BY-SA-3.0",
            default_license_url="https://creativecommons.org/licenses/by-sa/3.0/",
            default_cap=25,
        )
        return
    version, raw = raw_location("hypersim")
    csv_record = _download_meta(HYPERSIM_SPLIT, "hypersim", version, raw, writer)
    rows = _hypersim_rows(safe_path(writer.budget.root, csv_record["path"]), job.split, raw)
    cap = job.max_per_group if job.max_per_group is not None else 25
    selected = sample_grouped_rows(rows, job.count, job.seed, job.excluded, max_per_group=cap)
    writer.manifest["samples"] = selected
    writer.manifest["licenses"] = _license_counts(selected)
    writer.write()
    by_scene: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for sample in selected:
        by_scene[str(sample["group_id"])].append((sample, str(sample["archive_member"])))
    host = (job.option("base_url") or HYPERSIM_HOST).rstrip("/")
    archives = [
        (Source(f"{host}/{scene}.zip", f"{scene}.zip"), f"{raw}/scenes/{scene}.zip", members)
        for scene, members in sorted(by_scene.items())
    ]
    records = fetch_archives(
        writer,
        archives,
        workers=max(1, min(job.download_workers, 8)),
        checkpoint_every=job.checkpoint_every,
    )
    for record in records:
        writer.manifest["sources"].append(record)
        record_source(writer.budget.root, "hypersim", version, record)


def fetch_mapillary(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch sequence-capped Mapillary street-level images in parallel.

    Args:
        job: Selection parameters; ``max_per_group`` caps frames per sequence (default 10).
        writer: Manifest writer for this selection.
    """
    index_path = job.option("index")
    if index_path:
        _fetch_indexed(
            job,
            writer,
            index_path=index_path,
            default_license="CC-BY-SA-4.0",
            default_license_url="https://creativecommons.org/licenses/by-sa/4.0/",
            default_cap=10,
        )
        return
    token = job.option("token") or os.environ.get("MAPILLARY_ACCESS_TOKEN", "")
    if not token:
        raise ValueError(
            "Mapillary requires MAPILLARY_ACCESS_TOKEN (or job option 'token' / local 'index')."
        )
    bboxes = tuple(b.strip() for b in (job.option("bboxes") or "").split(";") if b.strip()) or DEFAULT_MAPILLARY_BBOXES
    rows = _query_mapillary(token, bboxes, job.count or 1000, writer)
    cap = job.max_per_group if job.max_per_group is not None else 10
    _select_and_fetch_images(job, writer, rows, default_cap=cap)


def fetch_openaerialmap(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch license-filtered OpenAerialMap RGB imagery in parallel.

    Only scenes explicitly carrying CC BY 4.0 or CC BY-SA 4.0 are retained; any
    NC/ND or unrecognised license is excluded.

    Args:
        job: Selection parameters; ``max_per_group`` caps images per provider (default 50).
        writer: Manifest writer for this selection.
    """
    index_path = job.option("index")
    if index_path:
        _fetch_indexed(
            job,
            writer,
            index_path=index_path,
            default_license="CC-BY-4.0",
            default_license_url="https://creativecommons.org/licenses/by/4.0/",
            default_cap=50,
            require_permissive_oam=True,
        )
        return
    rows = _query_openaerialmap(job.count or 500, writer)
    cap = job.max_per_group if job.max_per_group is not None else 50
    _select_and_fetch_images(job, writer, rows, default_cap=cap)


def fetch_trans10k(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch Trans10K transparent/reflective images in parallel.

    Args:
        job: Selection parameters; accepts an explicit ``index`` or queries the
            HF dataset files for ``rdyzakya/Trans10K-v2``.
        writer: Manifest writer for this selection.
    """
    index_path = job.option("index")
    if index_path:
        _fetch_indexed(
            job,
            writer,
            index_path=index_path,
            default_license="Apache-2.0-academic",
            default_license_url="https://github.com/xieenze/Segment_Transparent_Objects",
            default_cap=None,
        )
        return
    repo = job.option("hf_repo") or "rdyzakya/Trans10K-v2"
    rows = _query_hf_image_files(
        repo=repo,
        dataset="trans10k",
        license_name="Apache-2.0-academic",
        license_url="https://github.com/xieenze/Segment_Transparent_Objects",
        writer=writer,
    )
    _select_and_fetch_images(job, writer, rows, default_cap=job.max_per_group)


def fetch_blendedmvs(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch scene-capped BlendedMVS architecture/object views in parallel.

    Args:
        job: Selection parameters; ``max_per_group`` caps views per scene (default 20).
        writer: Manifest writer for this selection.
    """
    index_path = job.option("index")
    if index_path:
        _fetch_indexed(
            job,
            writer,
            index_path=index_path,
            default_license="CC-BY-4.0",
            default_license_url="https://creativecommons.org/licenses/by/4.0/",
            default_cap=20,
        )
        return
    base_url = (job.option("base_url") or "").rstrip("/")
    if not base_url:
        raise ValueError(
            "BlendedMVS requires a mirror 'base_url' or local 'index' option because upstream "
            "hosts scene archives across external mirrors."
        )
    version, raw = raw_location("blendedmvs")
    list_record = _download_meta(BLENDEDMVS_INDEX, "blendedmvs", version, raw, writer)
    scenes = [
        line.strip()
        for line in safe_path(writer.budget.root, list_record["path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    views_per_scene = job.max_per_group if job.max_per_group is not None else 20
    rows = _blendedmvs_rows(scenes, base_url, raw, views_per_scene)
    _select_and_fetch_images(job, writer, rows, default_cap=views_per_scene)


def fetch_suim(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch SUIM underwater RGB images in parallel.

    Args:
        job: Selection parameters; accepts a local ``index`` or queries HF dataset
            files for ``SatwikKambham/suim``.
        writer: Manifest writer for this selection.
    """
    index_path = job.option("index")
    if index_path:
        _fetch_indexed(
            job,
            writer,
            index_path=index_path,
            default_license="MIT-code-verify-images",
            default_license_url="https://irvlab.cs.umn.edu/resources/suim-dataset",
            default_cap=None,
        )
        return
    repo = job.option("hf_repo") or "SatwikKambham/suim"
    rows = _query_hf_image_files(
        repo=repo,
        dataset="suim",
        license_name="MIT-code-verify-images",
        license_url="https://irvlab.cs.umn.edu/resources/suim-dataset",
        writer=writer,
    )
    _select_and_fetch_images(job, writer, rows, default_cap=job.max_per_group)


def fetch_tartanair(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch trajectory-capped TartanAir synthetic RGB frames in parallel.

    Args:
        job: Selection parameters; ``max_per_group`` caps frames per trajectory (default 25).
        writer: Manifest writer for this selection.
    """
    index_path = job.option("index")
    if index_path:
        _fetch_indexed(
            job,
            writer,
            index_path=index_path,
            default_license="CC-BY-4.0",
            default_license_url="https://creativecommons.org/licenses/by/4.0/",
            default_cap=25,
        )
        return
    raw_envs = job.option("environments") or "abandonedfactory,amusement,carwelding"
    envs = [e.strip() for e in raw_envs.split(",") if e.strip()]
    host = (job.option("base_url") or TARTANAIR_HOST).rstrip("/")
    version, raw = raw_location("tartanair")
    cap = job.max_per_group if job.max_per_group is not None else 25
    rows = _tartanair_rows(envs, host, raw, cap)
    selected = sample_grouped_rows(rows, job.count, job.seed, job.excluded, max_per_group=cap)
    writer.manifest["samples"] = selected
    writer.manifest["licenses"] = _license_counts(selected)
    writer.write()
    by_archive: dict[tuple[str, str], list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for sample in selected:
        by_archive[(str(sample["archive_url"]), str(sample["archive_path"]))].append(
            (sample, str(sample["archive_member"]))
        )
    archives = [
        (Source(url, Path(rel).name), rel, members)
        for (url, rel), members in sorted(by_archive.items())
    ]
    records = fetch_archives(
        writer,
        archives,
        workers=max(1, min(job.download_workers, 8)),
        checkpoint_every=job.checkpoint_every,
    )
    for record in records:
        writer.manifest["sources"].append(record)
        record_source(writer.budget.root, "tartanair", version, record)


def _fetch_indexed(
    job: FetchJob,
    writer: SubsetWriter,
    *,
    index_path: str,
    default_license: str,
    default_license_url: str,
    default_cap: int | None,
    require_permissive_oam: bool = False,
) -> None:
    """Load candidate rows from a local JSON/JSONL/CSV index and fetch them in parallel.

    Supports both direct image URLs (``url``) and archive-backed members
    (``archive_url`` + ``archive_member``), so any expansion dataset can be
    driven deterministically from a pre-built or filtered catalog.

    Args:
        job: Fetch job parameters.
        writer: Manifest writer for this selection.
        index_path: Path to a ``.json``, ``.jsonl`` or ``.csv`` index file.
        default_license: License label used when a row omits ``license``.
        default_license_url: License URL used when a row omits ``license_url``.
        default_cap: Default per-group cap when ``job.max_per_group`` is unset.
        require_permissive_oam: When true, drop rows whose license is not permissive.
    """
    version, raw = raw_location(job.dataset)
    records = _read_index_file(Path(index_path).expanduser().resolve())
    rows: list[dict[str, Any]] = []
    for record in records:
        lic = str(record.get("license") or default_license)
        if require_permissive_oam and not _is_permissive_oam_license(lic):
            continue
        sample_id = str(record.get("id") or record.get("source_id") or "")
        if not sample_id:
            continue
        group_id = str(record.get("group_id") or record.get("scene") or record.get("sequence") or "")
        suffix = _image_suffix(str(record.get("url") or record.get("archive_member") or ".jpg"))
        safe_id = _sanitize_segment(sample_id)
        safe_group = _sanitize_segment(group_id) if group_id else "default"
        row: dict[str, Any] = {
            "id": sample_id,
            "image_key": f"{job.dataset}-{version}:{sample_id}",
            "group_id": group_id,
            "path": f"{raw}/{safe_group}/{safe_id}{suffix}",
            "image": {
                "id": sample_id,
                "source_id": sample_id,
                "group_id": group_id,
                "license": lic,
                "license_url": str(record.get("license_url") or default_license_url),
            },
        }
        if record.get("archive_url") and record.get("archive_member"):
            row["archive_url"] = str(record["archive_url"])
            row["archive_member"] = str(record["archive_member"])
            row["url"] = f"{record['archive_url']}#{record['archive_member']}"
        elif record.get("url"):
            row["url"] = str(record["url"])
        else:
            continue
        rows.append(row)
    cap = job.max_per_group if job.max_per_group is not None else default_cap
    selected = sample_grouped_rows(rows, job.count, job.seed, job.excluded, max_per_group=cap)
    writer.manifest["samples"] = selected
    writer.manifest["licenses"] = _license_counts(selected)
    writer.write()
    if selected and "archive_url" in selected[0]:
        by_archive: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
        for sample in selected:
            by_archive[str(sample["archive_url"])].append((sample, str(sample["archive_member"])))
        archives = [
            (Source(url, _sanitize_segment(Path(url).name) or "archive.zip"), f"{raw}/archives/{idx:04d}.zip", members)
            for idx, (url, members) in enumerate(sorted(by_archive.items()))
        ]
        for rec in fetch_archives(
            writer, archives, workers=max(1, min(job.download_workers, 8)), checkpoint_every=job.checkpoint_every
        ):
            writer.manifest["sources"].append(rec)
            record_source(writer.budget.root, job.dataset, version, rec)
    else:
        fetch_images(writer, workers=job.download_workers, checkpoint_every=job.checkpoint_every)


def _select_and_fetch_images(
    job: FetchJob,
    writer: SubsetWriter,
    rows: list[dict[str, Any]],
    *,
    default_cap: int | None,
) -> None:
    """Sample candidate image rows deterministically and download them in parallel.

    Args:
        job: Fetch job parameters.
        writer: Manifest writer for this selection.
        rows: Candidate image rows containing ``image_key``, ``url`` and ``path``.
        default_cap: Per-group cap applied during sampling.
    """
    selected = sample_grouped_rows(rows, job.count, job.seed, job.excluded, max_per_group=default_cap)
    writer.manifest["samples"] = selected
    writer.manifest["licenses"] = _license_counts(selected)
    writer.write()
    fetch_images(writer, workers=job.download_workers, checkpoint_every=job.checkpoint_every)


def _download_meta(
    source: Source,
    dataset: str,
    version: str,
    raw: str,
    writer: SubsetWriter,
) -> dict[str, Any]:
    """Download one dataset metadata file using the shared transport context.

    Args:
        source: Upstream metadata file source.
        dataset: Dataset key for the raw catalog.
        version: Short dataset version.
        raw: Relative ``raw/<dataset>/<version>`` prefix.
        writer: Manifest writer owning the budget and transport context.

    Returns:
        The stored-file receipt.
    """
    ctx = writer.context
    record = download(
        source,
        f"{raw}/{source.filename}",
        writer.budget,
        client=ctx.client if ctx is not None else None,
        host_limiter=ctx.host_limiter if ctx is not None else None,
    )
    writer.manifest["sources"].append(record)
    record_source(writer.budget.root, dataset, version, record)
    return record


def _hypersim_rows(csv_path: Path, split: str, raw: str) -> list[dict[str, Any]]:
    """Parse Hypersim's official split CSV into archive-backed sample rows.

    Args:
        csv_path: Local path to ``metadata_images_split_scene_v1.csv``.
        split: Requested split (``train``, ``val`` or ``test``).
        raw: Relative ``raw/hypersim/v1`` prefix.

    Returns:
        Candidate sample rows for ``split``.
    """
    rows: list[dict[str, Any]] = []
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            if record.get("split_partition_name") != split:
                continue
            scene = record["scene_name"]
            camera = record["camera_name"]
            frame = f"{int(record['frame_id']):04d}"
            sample_id = f"{scene}/{camera}/frame.{frame}"
            member = f"{scene}/images/scene_{camera}_final_preview/frame.{frame}.tonemap.jpg"
            rows.append(
                {
                    "id": sample_id,
                    "image_key": f"hypersim-v1:{sample_id}",
                    "group_id": scene,
                    "archive_member": member,
                    "url": f"{HYPERSIM_HOST}/{scene}.zip#{member}",
                    "path": f"{raw}/{scene}/{camera}/frame_{frame}.jpg",
                    "image": {
                        "id": sample_id,
                        "source_id": sample_id,
                        "group_id": scene,
                        "license": "CC-BY-SA-3.0",
                        "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
                    },
                }
            )
    return rows


def _query_mapillary(
    token: str,
    bboxes: tuple[str, ...],
    target_count: int,
    writer: SubsetWriter,
) -> list[dict[str, Any]]:
    """Query Mapillary Graph API v4 across bounding boxes for street-level images.

    Args:
        token: Mapillary API access token.
        bboxes: Comma-separated ``west,south,east,north`` boxes to query.
        target_count: Approximate upper bound of rows to collect.
        writer: Manifest writer providing the shared HTTP client.

    Returns:
        Candidate sample rows with sequence group ids and CC BY-SA 4.0 metadata.
    """
    _, raw = raw_location("mapillary")
    client = (writer.context.client if writer.context is not None else None) or HttpClient()
    limiter = writer.context.host_limiter if writer.context is not None else None
    per_box = max(50, (target_count * 2) // max(1, len(bboxes)))
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for bbox in bboxes:
        params = urlencode(
            {
                "access_token": token,
                "fields": "id,sequence,thumb_2048_url,thumb_1024_url,captured_at",
                "bbox": bbox,
                "limit": min(per_box, 2000),
            }
        )
        payload = client.fetch_json(f"{MAPILLARY_API}/images?{params}", host_limiter=limiter)
        for item in payload.get("data") or []:
            image_id = str(item.get("id") or "")
            url = str(item.get("thumb_2048_url") or item.get("thumb_1024_url") or "")
            if not image_id or not url or image_id in seen:
                continue
            seen.add(image_id)
            seq = _sanitize_segment(str(item.get("sequence") or "noseq"))
            rows.append(
                {
                    "id": image_id,
                    "image_key": f"mapillary-v4:{image_id}",
                    "group_id": seq,
                    "url": url,
                    "path": f"{raw}/{seq}/{_sanitize_segment(image_id)}.jpg",
                    "image": {
                        "id": image_id,
                        "source_id": image_id,
                        "group_id": seq,
                        "license": "CC-BY-SA-4.0",
                        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                    },
                }
            )
    return rows


def _query_openaerialmap(target_count: int, writer: SubsetWriter) -> list[dict[str, Any]]:
    """Query the OpenAerialMap catalog API and retain permissive CC BY / CC BY-SA imagery.

    Args:
        target_count: Approximate number of candidate rows to retrieve.
        writer: Manifest writer providing the shared HTTP client.

    Returns:
        Permissively licensed aerial image rows.
    """
    _, raw = raw_location("openaerialmap")
    client = (writer.context.client if writer.context is not None else None) or HttpClient()
    limiter = writer.context.host_limiter if writer.context is not None else None
    rows: list[dict[str, Any]] = []
    page = 1
    while len(rows) < target_count * 2:
        params = urlencode({"limit": 100, "page": page})
        payload = client.fetch_json(f"{OPENAERIALMAP_API}?{params}", host_limiter=limiter)
        results = payload.get("results") or []
        if not results:
            break
        for item in results:
            lic = str(item.get("license") or "")
            if not _is_permissive_oam_license(lic):
                continue
            item_id = str(item.get("_id") or item.get("uuid") or "")
            props = item.get("properties") or {}
            url = str(props.get("thumbnail") or item.get("uuid") or "")
            if not item_id or not url.startswith("http"):
                continue
            provider = _sanitize_segment(str(item.get("provider") or "oin"))
            suffix = _image_suffix(url)
            rows.append(
                {
                    "id": item_id,
                    "image_key": f"openaerialmap-v1:{item_id}",
                    "group_id": provider,
                    "url": url,
                    "path": f"{raw}/{provider}/{_sanitize_segment(item_id)}{suffix}",
                    "image": {
                        "id": item_id,
                        "source_id": item_id,
                        "group_id": provider,
                        "license": lic,
                        "license_url": "https://openaerialmap.org/legal/",
                    },
                }
            )
        if len(results) < 100:
            break
        page += 1
    return rows


def _query_hf_image_files(
    *,
    repo: str,
    dataset: str,
    license_name: str,
    license_url: str,
    writer: SubsetWriter,
) -> list[dict[str, Any]]:
    """List direct image files in a Hugging Face dataset repository via the Hub API.

    Args:
        repo: Hugging Face dataset repository id (``owner/name``).
        dataset: Omni dataset key.
        license_name: License string recorded on every sample.
        license_url: License URL recorded on every sample.
        writer: Manifest writer providing the shared HTTP client.

    Returns:
        Candidate image rows for every RGB image sibling in ``repo``.
    """
    version, raw = raw_location(dataset)
    client = (writer.context.client if writer.context is not None else None) or HttpClient()
    limiter = writer.context.host_limiter if writer.context is not None else None
    info = client.fetch_json(f"https://huggingface.co/api/datasets/{repo}", host_limiter=limiter)
    rows: list[dict[str, Any]] = []
    for sibling in info.get("siblings") or []:
        name = str(sibling.get("rfilename") or "")
        suffix = Path(name).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        group = _sanitize_segment(Path(name).parent.as_posix() or "root")
        stem = _sanitize_segment(Path(name).stem)
        rows.append(
            {
                "id": name,
                "image_key": f"{dataset}-{version}:{name}",
                "group_id": group,
                "url": f"https://huggingface.co/datasets/{repo}/resolve/main/{name}",
                "path": f"{raw}/{group}/{stem}{suffix}",
                "image": {
                    "id": name,
                    "source_id": name,
                    "group_id": group,
                    "license": license_name,
                    "license_url": license_url,
                },
            }
        )
    if not rows:
        raise ValueError(
            f"{repo} exposes no direct image files (it may be Parquet-only); pass job option 'index' "
            "pointing to an extracted image index."
        )
    return rows


def _blendedmvs_rows(scenes: list[str], base_url: str, raw: str, views_per_scene: int) -> list[dict[str, Any]]:
    """Build candidate BlendedMVS view rows from scene ids and a mirror base URL.

    Args:
        scenes: Scene identifiers from ``training_list.txt``.
        base_url: Base HTTP URL hosting ``<scene>/blended_images/<idx>.jpg``.
        raw: Relative ``raw/blendedmvs/v1`` prefix.
        views_per_scene: Number of sequential view indices enumerated per scene.

    Returns:
        Candidate image rows.
    """
    rows: list[dict[str, Any]] = []
    for scene in scenes:
        safe_scene = _sanitize_segment(scene)
        for idx in range(views_per_scene):
            view = f"{idx:08d}"
            sample_id = f"{safe_scene}/{view}"
            rows.append(
                {
                    "id": sample_id,
                    "image_key": f"blendedmvs-v1:{sample_id}",
                    "group_id": safe_scene,
                    "url": f"{base_url}/{safe_scene}/blended_images/{view}.jpg",
                    "path": f"{raw}/{safe_scene}/{view}.jpg",
                    "image": {
                        "id": sample_id,
                        "source_id": sample_id,
                        "group_id": safe_scene,
                        "license": "CC-BY-4.0",
                        "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    },
                }
            )
    return rows


def _tartanair_rows(envs: list[str], host: str, raw: str, frames_per_env: int) -> list[dict[str, Any]]:
    """Build candidate TartanAir archive-backed frame rows for selected environments.

    Args:
        envs: TartanAir environment names (for example ``abandonedfactory``).
        host: Base URL hosting ``<env>/Easy/image_left.zip``.
        raw: Relative ``raw/tartanair/v2`` prefix.
        frames_per_env: Frame count enumerated per environment trajectory.

    Returns:
        Candidate archive-backed sample rows.
    """
    rows: list[dict[str, Any]] = []
    for env in envs:
        safe_env = _sanitize_segment(env)
        archive_url = f"{host}/{safe_env}/Easy/image_left.zip"
        archive_rel = f"{raw}/archives/{safe_env}_Easy_image_left.zip"
        for idx in range(frames_per_env):
            frame = f"{idx:06d}_left.png"
            sample_id = f"{safe_env}/Easy/P000/{idx:06d}"
            member = f"{safe_env}/Easy/P000/image_left/{frame}"
            rows.append(
                {
                    "id": sample_id,
                    "image_key": f"tartanair-v2:{sample_id}",
                    "group_id": f"{safe_env}/Easy/P000",
                    "archive_url": archive_url,
                    "archive_path": archive_rel,
                    "archive_member": member,
                    "url": f"{archive_url}#{member}",
                    "path": f"{raw}/{safe_env}/Easy_P000/{idx:06d}.png",
                    "image": {
                        "id": sample_id,
                        "source_id": sample_id,
                        "group_id": f"{safe_env}/Easy/P000",
                        "license": "CC-BY-4.0",
                        "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    },
                }
            )
    return rows


def _read_index_file(path: Path) -> list[dict[str, Any]]:
    """Read candidate rows from a local ``.json``, ``.jsonl`` or ``.csv`` file.

    Args:
        path: Local index path.

    Returns:
        List of row dictionaries.

    Raises:
        ValueError: If the file does not exist or has an unsupported format.
    """
    if not path.is_file():
        raise ValueError(f"Index file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [dict(item) for item in data]
        if isinstance(data, dict) and isinstance(data.get("samples"), list):
            return [dict(item) for item in data["samples"]]
        raise ValueError(f"JSON index must be a list or contain 'samples': {path}")
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            return [dict(row) for row in csv.DictReader(stream)]
    raise ValueError(f"Unsupported index format ({suffix}); use .jsonl, .json or .csv: {path}")


def _is_permissive_oam_license(value: str) -> bool:
    """Return whether an OpenAerialMap license string is permissive CC BY / CC BY-SA.

    Args:
        value: Raw license string from OAM metadata.

    Returns:
        True for CC BY 4.0 and CC BY-SA 4.0, false for NC/ND or unknown terms.
    """
    normalized = value.strip().lower()
    if "nc" in normalized or "nd" in normalized:
        return False
    return normalized in PERMISSIVE_OAM_LICENSES


def _sanitize_segment(value: str) -> str:
    """Normalize an upstream id into a safe, stable filename segment.

    Args:
        value: Raw dataset/scene/image identifier.

    Returns:
        Identifier containing only ``[A-Za-z0-9._-]``.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    return cleaned or "item"


def _image_suffix(url_or_path: str) -> str:
    """Infer a supported image extension from a URL or path, defaulting to ``.jpg``.

    Args:
        url_or_path: URL or relative member path.

    Returns:
        One of ``.jpg``, ``.jpeg``, ``.png`` or ``.webp``.
    """
    clean = url_or_path.split("?", 1)[0].split("#", 1)[0]
    suffix = Path(clean).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"


def _license_counts(samples: list[dict[str, Any]]) -> dict[str, int]:
    """Aggregate per-sample license counts for the selection manifest.

    Args:
        samples: Selected sample rows.

    Returns:
        Mapping from license identifier to sample count.
    """
    counts: dict[str, int] = {}
    for sample in samples:
        lic = str((sample.get("image") or {}).get("license") or "unknown")
        counts[lic] = counts.get(lic, 0) + 1
    return counts


#: Expansion fetchers registered into ``omni.data.fetch.FETCHERS``.
EXPANSION_FETCHERS = {
    "hypersim": fetch_hypersim,
    "mapillary": fetch_mapillary,
    "trans10k": fetch_trans10k,
    "blendedmvs": fetch_blendedmvs,
    "openaerialmap": fetch_openaerialmap,
    "suim": fetch_suim,
    "tartanair": fetch_tartanair,
}
assert set(EXPANSION_FETCHERS).issubset(DATASETS)
