"""Scan an image directory once, split it, and publish portable split lists.

This module is deliberately torch-free and PIL-free: it only stats directory
entries so it can run on ``omni --help`` and ``--dry-run`` paths. A split is a
plain ``train.txt``/``val.txt`` pair plus a ``manifest.json`` receipt; reading a
split back never enumerates the image directory again.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from stat import S_ISREG
from typing import Any, cast

from omni.core.storage import (
    RootResolver,
    atomic_write_bytes,
    json_bytes,
    safe_path,
    sha256,
    stat_worker_limit,
    utc_now,
)
from omni.data.split_index import (
    SPLIT_INDEX,
    read_split_index_rows,
    split_index_binding,
    write_split_index,
)

#: Split-list write size, in lines per chunk.
_WRITE_CHUNK = 8192
#: Manifest schema version written by ``write_split``.
_VERSION = 1
#: JSON keys that record an image's relative path in an evaluation bundle.
_BENCHMARK_PATH_KEYS = frozenset({"path", "relative_path", "image_path", "file", "file_path"})
#: JSON keys that record a file's byte size in an evaluation bundle.
_BENCHMARK_SIZE_KEYS = frozenset({"bytes", "size", "file_size", "byte_size"})


def scan_image_directory(
    images: Path,
    *,
    extensions: Sequence[str] = (".jpg", ".jpeg", ".png", ".webp"),
    holdout: Path | None = None,
    holdout_fraction: float = 0.05,
    seed: int = 42,
    split_out: Path | None = None,
    allow_benchmark_path: bool = False,
    strict_split: bool = False,
    stratify_by_dir: bool = False,
) -> list[dict[str, Any]]:
    """Scan once, assign partitions, and write the two split lists as a by-product.

    Args:
        images: Directory holding the image tree.
        extensions: File suffixes to keep, with or without a leading dot.
        holdout: Optional newline-separated relative paths forced into ``valid``.
        holdout_fraction: Seeded fraction of the corpus to draw when no holdout
            file is given; must be strictly between 0 and 1.
        seed: Salt for the deterministic draw; changing it reshuffles the split.
        split_out: Optional directory receiving ``train.txt``, ``val.txt`` and
            ``manifest.json``.
        allow_benchmark_path: Permit images that a sibling ``evaluation.json``
            records as held-out benchmark data.
        strict_split: Raise instead of warning on cross-split equal file sizes.
        stratify_by_dir: Draw ``valid`` within each top-level directory so every
            source gets about ``holdout_fraction``; ignored when ``holdout`` is given.

    Returns:
        Rows sorted by posix relative path, each with a ``train``/``valid``
        partition and a stat-only image record.

    Raises:
        ValueError: If the directory is missing, the fraction is invalid, the
            holdout file names an unknown path, a benchmark image is selected,
            the validation floor is not met, or ``strict_split`` finds an
            equal-size pair.
    """
    root = Path(images).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be strictly between 0 and 1.")
    suffixes = _normalize_extensions(extensions)
    excluded = Path(split_out).expanduser().resolve() if split_out is not None else None
    holdout_paths = _load_holdout(holdout, root) if holdout is not None else None
    benchmark_paths, benchmark_sizes = _benchmark_records(root)
    relatives = sorted(_iter_images(root, root, suffixes, excluded, set()))
    stratified = (
        _stratified_valid(relatives, seed, holdout_fraction)
        if stratify_by_dir and holdout_paths is None
        else None
    )
    partitions: list[tuple[str, str]] = []
    for relative in relatives:
        if "\n" in relative or "\r" in relative:
            raise ValueError(f"Image path contains a newline and cannot be written to a split list: {relative!r}")
        if holdout_paths is not None:
            split = "valid" if relative in holdout_paths else "train"
        elif stratified is not None:
            split = "valid" if relative in stratified else "train"
        else:
            split = "valid" if _drawn_valid(relative, seed, holdout_fraction) else "train"
        partitions.append((relative, split))
    rows = _stat_rows(root, partitions)
    if not rows:
        raise ValueError(f"No images with extensions {sorted(suffixes)} found under {root}.")
    if not allow_benchmark_path:
        _warn_benchmark_rows(rows, benchmark_paths, benchmark_sizes)
    if holdout_paths is not None:
        missing = holdout_paths - {row["sample_id"] for row in rows}
        if missing:
            raise ValueError(
                f"{len(missing)} holdout entr(ies) were not scanned, e.g. {sorted(missing)[0]!r}. "
                "Check the extension or the path spelling; a holdout image must not fall back to train."
            )
    _check_valid_floor(rows)
    _check_shared_sizes(rows, strict=strict_split)
    if split_out is not None:
        _write_scan_split(split_out, rows, root, holdout, holdout_fraction, seed, stratify_by_dir)
    return rows


def list_images(
    images: Path,
    *,
    extensions: Sequence[str] = (".jpg", ".jpeg", ".png", ".webp"),
) -> list[dict[str, Any]]:
    """List every matching image under ``images`` without assigning or checking splits.

    Used by cache prefill so small directories (even one image) can be warmed without
    triggering the training split's validation-floor or shared-size checks.

    Args:
        images: Directory holding the image tree.
        extensions: File suffixes to keep, with or without a leading dot.

    Returns:
        Stat-only image rows sorted by posix relative path.

    Raises:
        ValueError: If the directory is missing or contains no matching images.
    """
    root = Path(images).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    suffixes = _normalize_extensions(extensions)
    relatives = sorted(_iter_images(root, root, suffixes, None, set()))
    rows = _stat_rows(root, [(relative, "unsplit") for relative in relatives])
    if not rows:
        raise ValueError(f"No images with extensions {sorted(suffixes)} found under {root}.")
    return rows


def read_split(
    split: Path, root: Path, *, write_index: bool = True, use_index: bool = True
) -> list[dict[str, Any]]:
    """Rebuild rows from a written split, preferring its saved stat index.

    The manifest's ``image_root`` pins the directory the scan ran against. A
    manifest that also records ``"portable": true`` may be read from any root,
    which is how a published dataset keeps its partition after extraction
    somewhere else; every listed path is still required to exist under ``root``.

    Args:
        split: Directory containing ``manifest.json``, ``train.txt`` and
            ``val.txt``.
        root: Image root the manifest was written against; must match unless the
            manifest is portable.
        write_index: Save the rebuilt index beside the split when it was missing.
        use_index: Read the saved index when it is usable. Pass ``False`` to
            re-stat the images, as a content verification requires.

    Returns:
        Rows sorted by relative path.

    Raises:
        ValueError: If the manifest is missing, the lists no longer match their
            digests, a listed image is absent, or a non-portable manifest was
            written for another root.
    """
    rows, _cached, _paths, _digests = read_split_rows(
        split, root, write_index=write_index, use_index=use_index
    )
    return rows


def read_split_rows(
    split: Path,
    root: Path,
    *,
    write_index: bool = True,
    use_index: bool = True,
    verbatim: bool = False,
) -> tuple[list[dict[str, Any]], bool, list[tuple[str, str]], dict[str, str]]:
    """Rebuild split rows and report where they came from, with the paths and digests read.

    Args:
        split: Directory containing ``manifest.json``, ``train.txt`` and ``val.txt``.
        root: Image root the manifest was written against.
        write_index: Save a rebuilt index beside the split when it was missing.
        use_index: Read the saved index when it is usable.
        verbatim: Keep whitespace inside listed paths; use for lists written by a scan.

    Returns:
        ``(rows, cached, paths, digests)``: the rows, whether they came from the saved
        index rather than a fresh stat, and the validated ``(relative, partition)``
        pairs and digests :func:`read_split_index` read from the same bytes.

    Raises:
        ValueError: If the manifest is missing, mismatched, the lists are stale or
            overlapping, or a listed image is absent or unsafe.
    """
    split_dir = Path(split).expanduser().resolve()
    image_root = Path(root).expanduser().resolve()
    paths, digests = read_split_index(split_dir, image_root, verbatim=verbatim)
    binding = split_index_binding(image_root, digests)
    if use_index:
        cached = read_split_index_rows(split_dir / SPLIT_INDEX, paths, binding)
        if cached is not None:
            return cached, True, paths, digests
        if (split_dir / SPLIT_INDEX).is_file():
            print(
                f"Split index {split_dir / SPLIT_INDEX} is unusable (stale or keyed to another root); "
                "re-statting images.",
                file=sys.stderr,
            )
    rows = _stat_rows(image_root, paths)
    if write_index:
        _write_split_index(split_dir, binding, rows)
    return rows, False, paths, digests


def read_split_index(
    split: Path, root: Path, *, verbatim: bool = False
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Read the validated split paths and file digests without accessing any images.

    The paths are sorted in the same order as ``read_split``. The digests are
    computed from the current manifest and both lists, even for older manifests
    that did not record list digests themselves. Use ``verbatim`` for lists
    written by an image scan, where whitespace can be part of a filename.
    """
    split_dir = Path(split).expanduser().resolve()
    image_root = Path(root).expanduser().resolve()
    manifest_path = split_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"Split manifest not found: {manifest_path}. Run the scan without --split first to write it."
        )
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid split manifest: {manifest_path}")
    recorded = manifest.get("image_root")
    matches = isinstance(recorded, str) and Path(recorded).expanduser().resolve() == image_root
    if not matches and manifest.get("portable") is not True:
        raise ValueError(
            f"Split was written for image root {recorded!r}, not {str(image_root)!r}. "
            "A portable manifest (portable: true) may be read from any root; rerun the scan otherwise."
        )
    digests = {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}
    paths: list[tuple[str, str]] = []
    train: set[str] = set()
    for name, field, partition in (
        ("train.txt", "train_txt_sha256", "train"), ("val.txt", "val_txt_sha256", "valid")
    ):
        expected = manifest.get(field)
        listing = split_dir / name
        contents = listing.read_bytes()
        actual = digests[field] = hashlib.sha256(contents).hexdigest()
        if expected and actual != expected:
            raise ValueError(f"{listing} no longer matches the manifest digest; rerun the scan to regenerate it.")
        text = contents.decode("utf-8")
        if verbatim:
            relatives = [line for line in text.split("\n") if line]
        else:
            relatives = [line.strip() for line in text.splitlines() if line.strip()]
        if partition == "train":
            train.update(relatives)
        else:
            overlap = train.intersection(relatives)
            if overlap:
                raise ValueError(f"Split lists overlap on {len(overlap)} image(s); rerun the scan.")
        paths.extend((relative, partition) for relative in relatives)
    paths.sort()
    return paths, digests


def write_split(
    split: Path,
    train: Sequence[str],
    valid: Sequence[str],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Write ``train.txt``/``val.txt`` and ``manifest.json`` atomically.

    Args:
        split: Directory receiving the three files; created when missing.
        train: Relative posix paths assigned to the training partition.
        valid: Relative posix paths assigned to the validation partition.
        meta: Manifest fields such as ``image_root``, ``algorithm``, ``seed``,
            ``holdout_fraction`` and ``holdout_file``. Record ``portable: True``
            when the partition should stay usable after the images move, as a
            published dataset's do.

    Returns:
        The manifest document written, so a caller can digest the bytes it wrote.

    Raises:
        ValueError: If the caller's metadata has no recordable ``image_root``.
    """
    split_dir = Path(split).expanduser().resolve()
    split_dir.mkdir(parents=True, exist_ok=True)
    train_digest = _write_list(split_dir / "train.txt", train)
    valid_digest = _write_list(split_dir / "val.txt", valid)
    if "image_root" not in meta:
        raise ValueError("Split metadata must record image_root.")
    document: dict[str, Any] = {"kind": "omni-image-split", "version": _VERSION}
    document.update(meta)
    document["image_root"] = str(Path(document["image_root"]).expanduser().resolve())
    document["counts"] = {"train": len(train), "valid": len(valid)}
    document["train_txt_sha256"] = train_digest
    document["val_txt_sha256"] = valid_digest
    document["created_utc"] = utc_now()
    atomic_write_bytes(split_dir / "manifest.json", json_bytes(document))
    return document


def _normalize_extensions(extensions: Sequence[str]) -> set[str]:
    """Lowercase suffixes and add a leading dot where the caller omitted it."""
    suffixes = set()
    for extension in extensions:
        suffix = extension.strip().lower()
        if suffix:
            suffixes.add(suffix if suffix.startswith(".") else f".{suffix}")
    if not suffixes:
        raise ValueError("At least one image extension is required.")
    return suffixes


def _iter_images(
    directory: Path,
    root: Path,
    suffixes: set[str],
    excluded: Path | None,
    visited: set[Path],
) -> Iterator[str]:
    """Yield matching relative paths beneath one directory, skipping caches and the split output."""
    resolved = directory.resolve()
    if resolved in visited:
        return
    visited.add(resolved)
    with os.scandir(directory) as iterator:
        entries = sorted(iterator, key=lambda entry: entry.name)
    for entry in entries:
        if entry.is_dir(follow_symlinks=True):
            if entry.name.endswith(".cache"):
                continue
            path = Path(entry.path)
            if excluded is not None and path.resolve() == excluded:
                continue
            yield from _iter_images(path, root, suffixes, excluded, visited)
            continue
        if os.path.splitext(entry.name)[1].lower() not in suffixes:
            continue
        if entry.is_symlink() and not entry.is_file(follow_symlinks=True):
            continue
        yield os.path.relpath(entry.path, root).replace(os.sep, "/")


def _load_holdout(holdout: Path, root: Path) -> set[str]:
    """Read forced validation paths, ignoring blank lines and ``#`` comments.

    Entries are resolved and re-expressed as the canonical posix path relative to
    ``root``. Comparing the raw text would let ``./sub/x.jpg`` or ``sub//x.jpg``
    validate yet match no scanned row, silently sending a holdout image to train.

    Args:
        holdout: Text file of relative paths.
        root: Image root.

    Returns:
        Canonical posix relative paths.

    Raises:
        ValueError: If any listed path is unsafe, absent, or not a regular file.
    """
    paths: set[str] = set()
    for line in Path(holdout).expanduser().read_text(encoding="utf-8").splitlines():
        relative = line.strip()
        if not relative or relative.startswith("#"):
            continue
        target = safe_path(root, relative)
        if not target.is_file():
            raise ValueError(f"Holdout entry not found under {root}: {relative}")
        paths.add(target.relative_to(root).as_posix())
    return paths


def _drawn_valid(relative: str, seed: int, fraction: float) -> bool:
    """Decide the deterministic partition of one path from its salted digest."""
    digest = hashlib.sha256(f"{seed}:{relative}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10000
    return bucket < round(fraction * 10000)


def _stratified_valid(relatives: Sequence[str], seed: int, fraction: float) -> set[str]:
    """Pick each top-level directory's validation share by salted digest rank.

    Args:
        relatives: Posix relative paths of every scanned image.
        seed: Salt shared with the flat draw.
        fraction: Target validation share per directory.

    Returns:
        The relative paths assigned to ``valid``; directories with one image keep it in train.
    """
    groups: dict[str, list[str]] = {}
    for relative in relatives:
        source = relative.split("/", 1)[0] if "/" in relative else "root"
        groups.setdefault(source, []).append(relative)
    chosen: set[str] = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        count = min(len(members) - 1, max(1, round(fraction * len(members))))
        ranked = sorted(members, key=lambda item: hashlib.sha256(f"{seed}:{item}".encode()).digest())
        chosen.update(ranked[:count])
    return chosen


def _check_valid_floor(rows: Sequence[dict[str, Any]]) -> None:
    """Reject an empty or vanishingly small validation split; warn below 100 images."""
    valid = sum(1 for row in rows if row["partition"] == "valid")
    total = len(rows)
    if valid == 0 or valid * 50 < total:
        raise ValueError(
            f"Validation split has {valid} of {total} images; need a non-empty split of at least "
            "2 percent of the corpus."
        )
    if valid < 100:
        print(
            f"Warning: validation split has {valid} of {total} images; checkpoint selection "
            "will be noisy. Use a larger --holdout-fraction or a separate holdout.",
            flush=True,
        )


def _check_shared_sizes(rows: Sequence[dict[str, Any]], *, strict: bool) -> None:
    """Warn, or raise when strict, about train and valid rows sharing a byte size."""
    valid_by_size: dict[int, list[str]] = {}
    for row in rows:
        if row["partition"] == "valid":
            valid_by_size.setdefault(row["image"]["size"], []).append(row["sample_id"])
    pairs: list[tuple[str, str, int]] = []
    total = 0
    for row in rows:
        if row["partition"] != "train":
            continue
        size = row["image"]["size"]
        others = valid_by_size.get(size)
        if not others:
            continue
        total += len(others)
        if len(pairs) < 5:
            pairs.extend((row["sample_id"], other, size) for other in others[: 5 - len(pairs)])
    if not total:
        return
    if strict:
        raise ValueError(f"Found {total} cross-split equal-size pairs; rerun without strict_split to allow them.")
    for train_path, valid_path, size in pairs:
        print(
            f"Warning: train and valid images share byte size {size}: {train_path} vs {valid_path}",
            file=sys.stderr,
        )
    if total > len(pairs):
        print(f"Warning: {total - len(pairs)} more cross-split equal-size pairs.", file=sys.stderr)


def _benchmark_records(root: Path) -> tuple[set[str], set[int]]:
    """Collect recorded benchmark paths and byte sizes from nearby evaluation bundles."""
    paths: set[str] = set()
    sizes: set[int] = set()
    for candidate in (root / "evaluation.json",):
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as error:
            print(f"Warning: cannot parse benchmark file {candidate}: {error}", file=sys.stderr)
            continue
        _collect_benchmark(payload, paths, sizes)
    return paths, sizes


def _collect_benchmark(value: Any, paths: set[str], sizes: set[int]) -> None:
    """Walk a decoded evaluation bundle and collect its recorded paths and sizes."""
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = key.lower() if isinstance(key, str) else ""
            if normalized in _BENCHMARK_PATH_KEYS and isinstance(item, str) and item:
                paths.add(item.replace("\\", "/"))
            elif normalized in _BENCHMARK_SIZE_KEYS and isinstance(item, int) and not isinstance(item, bool):
                sizes.add(item)
            _collect_benchmark(item, paths, sizes)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_benchmark(item, paths, sizes)


def _benchmark_hit(relative: str, size: int, paths: set[str], sizes: set[int]) -> str | None:
    """Return what a scanned image matches in the benchmark bundle, or ``None``."""
    scanned = relative.lstrip("./")
    for recorded in paths:
        candidate = recorded.lstrip("./")
        if candidate and (
            scanned == candidate
            or scanned.endswith(f"/{candidate}")
            or candidate.endswith(f"/{scanned}")
        ):
            return f"path {recorded}"
    if size in sizes:
        return f"byte size {size}"
    return None


def _write_scan_split(
    split_out: Path,
    rows: Sequence[dict[str, Any]],
    root: Path,
    holdout: Path | None,
    holdout_fraction: float,
    seed: int,
    stratify_by_dir: bool = False,
) -> None:
    """Write the scan's own partitions and their stat index, recording how they were drawn."""
    if holdout is not None:
        algorithm = "holdout-file"
    elif stratify_by_dir:
        algorithm = "sha256-rank-stratified-by-dir"
    else:
        algorithm = "sha256-salted-mod-10000"
    meta: dict[str, Any] = {
        "image_root": str(root),
        "algorithm": algorithm,
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "holdout_file": str(Path(holdout).expanduser().resolve()) if holdout is not None else None,
        "holdout_sha256": sha256(holdout) if holdout is not None else None,
        "stratify_by_dir": bool(stratify_by_dir),
    }
    train = [row["sample_id"] for row in rows if row["partition"] == "train"]
    valid = [row["sample_id"] for row in rows if row["partition"] == "valid"]
    document = write_split(split_out, train, valid, meta)
    split_dir = Path(split_out).expanduser().resolve()
    digests = {
        "manifest_sha256": hashlib.sha256(json_bytes(document)).hexdigest(),
        "train_txt_sha256": document["train_txt_sha256"],
        "val_txt_sha256": document["val_txt_sha256"],
    }
    _store_split_index(split_dir, split_index_binding(root, digests), rows)


def _write_list(path: Path, relatives: Sequence[str]) -> str:
    """Write one sorted path list once, in chunks, then atomically replace it.

    The staging name is unique per process, so two concurrent scans cannot truncate
    each other's temp file.

    Args:
        path: Destination list file.
        relatives: Relative posix paths to write, sorted before writing.

    Returns:
        SHA-256 of the written bytes.
    """
    lines = sorted(relatives)
    digest = hashlib.sha256()
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n", buffering=1024 * 1024) as stream:
            for start in range(0, len(lines), _WRITE_CHUNK):
                chunk = "".join(f"{line}\n" for line in lines[start : start + _WRITE_CHUNK])
                digest.update(chunk.encode("utf-8"))
                stream.write(chunk)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def _stat_rows(root: Path, paths: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    """Build stat-only rows for validated paths with a bounded thread pool.

    Args:
        root: Resolved root every path is measured from.
        paths: ``(relative, partition)`` pairs in final row order.

    Returns:
        One stat-only row per path, in the same order.

    Raises:
        ValueError: If a path is unsafe, whitespace-padded, missing or not a
            regular file, or ``OMNI_SCAN_THREADS`` is invalid.
    """
    resolver = RootResolver(root, (relative for relative, _ in paths))
    rows: list[dict[str, Any] | None] = [None] * len(paths)
    workers = _worker_count(len(paths))
    chunk = len(paths) if workers == 1 else max(1, -(-len(paths) // (workers * 4)))

    def run(start: int) -> None:
        """Stat one contiguous chunk of paths into the shared result list."""
        for index in range(start, min(start + chunk, len(paths))):
            relative, partition = paths[index]
            if relative != relative.strip() or "\n" in relative or "\r" in relative:
                raise ValueError(f"Split list path has stray whitespace or a newline: {relative!r}")
            try:
                info = resolver.stat(relative)
            except FileNotFoundError as error:
                raise ValueError(f"Split list names a missing file: {relative!r}") from error
            except OSError as error:
                raise ValueError(f"Cannot stat split path {relative!r}: {error}") from error
            if not S_ISREG(info.st_mode):
                raise ValueError(f"Split list names a non-regular file: {relative!r}")
            rows[index] = {
                "sample_id": relative,
                "partition": partition,
                "image": {"path": relative, "size": info.st_size, "mtime_ns": info.st_mtime_ns},
            }

    if workers == 1:
        run(0)
    else:
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = [pool.submit(run, start) for start in range(0, len(paths), chunk)]
            for future in as_completed(futures):
                future.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
    return cast(list[dict[str, Any]], rows)


def _worker_count(total: int) -> int:
    """Size the stat pool to the work: one worker per 128 paths, up to the configured limit.

    Args:
        total: Number of paths to stat.

    Returns:
        A worker count between one and the configured limit.

    Raises:
        ValueError: If ``OMNI_SCAN_THREADS`` is not a positive integer.
    """
    return max(1, min(stat_worker_limit(), -(-total // 128)))


def _write_split_index(
    split_dir: Path, binding: dict[str, str], rows: Sequence[dict[str, Any]]
) -> None:
    """Save the stat index beside a split, ignoring a portable or read-only split.

    The index is optional: rows that are not strictly ordered (for example a
    hand-edited list naming one image twice) are left unindexed rather than
    failing a run that would otherwise stat them.

    Args:
        split_dir: Resolved split directory.
        binding: Identity the index is keyed to.
        rows: Rows in split order.
    """
    try:
        manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if manifest.get("portable") is True:
        return
    _store_split_index(split_dir, binding, rows)


def _store_split_index(
    split_dir: Path, binding: dict[str, str], rows: Sequence[dict[str, Any]]
) -> None:
    """Write the stat index for rows that are already known to be in split order.

    Args:
        split_dir: Resolved split directory.
        binding: Identity the index is keyed to.
        rows: Rows in split order.
    """
    previous: str | None = None
    for row in rows:
        sample_id = row["sample_id"]
        if previous is not None and sample_id <= previous:
            return
        previous = sample_id
    try:
        write_split_index(
            split_dir / SPLIT_INDEX,
            binding,
            (row["image"]["size"] for row in rows),
            (row["image"]["mtime_ns"] for row in rows),
            len(rows),
        )
    except OSError:
        return


def _warn_benchmark_rows(
    rows: Sequence[dict[str, Any]], paths: set[str], sizes: set[int]
) -> None:
    """Warn about scanned images that a sibling benchmark bundle records as held out."""
    if not paths and not sizes:
        return
    for row in rows:
        hit = _benchmark_hit(row["sample_id"], int(row["image"]["size"]), paths, sizes)
        if hit is not None:
            print(
                f"Warning: {row['sample_id']} matches {hit} in evaluation.json; "
                "benchmark images must not train.",
                file=sys.stderr,
            )
