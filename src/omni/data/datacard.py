"""Generate reproducible Markdown datacards for published Omni datasets."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

_EXPORT_HOME = 'export OMNI_DATA_HOME="${OMNI_DATA_HOME:-$PWD/omni-depth-pilot}"'


def depth_datacard(
    metadata: dict[str, Any],
    report: dict[str, Any],
    evaluation: dict[str, Any] | None = None,
    *,
    root: Path | None = None,
    selections: dict[str, str] | None = None,
) -> bytes:
    """Render a Markdown datacard for a published depth dataset.

    Args:
        metadata: Parsed ``dataset.json`` payload for ``omni-depth-dataset``.
        report: Parsed ``report.json`` overlap and coverage summary.
        evaluation: Optional ``evaluation.json`` held-out benchmark bundle.
        root: Optional data root used to make selection paths concise.
        selections: Optional mapping of role (``train``, ``val``, ``test``,
            ``extra``, ``label_set``) to CLI-ready selection or label-set names.

    Returns:
        UTF-8 encoded Markdown bytes for ``DATACARD.md``.
    """
    name = str(metadata.get("name", "unknown"))
    counts = metadata.get("counts", {})
    recipe = metadata.get("depth_recipe", {})
    teacher = metadata.get("teacher", {})
    split_recipe = metadata.get("split_recipe", {})
    resolved = selections or _infer_depth_selections(metadata, root)

    teacher_name = recipe.get("teacher", teacher.get("model", "unknown"))
    teacher_rev = str(recipe.get("model_revision", ""))[:12]
    grid = f"{recipe.get('label_size', '?')}x{recipe.get('label_size', '?')}"
    grid_meta = f"{recipe.get('storage_dtype', '?')}, {recipe.get('precision', '?')}"
    target = recipe.get("target", "relative inverse depth, larger=nearer, not meters")

    lines = [
        f"# Dataset Card: `{name}`",
        "",
        "## Overview",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Kind | `{metadata.get('kind', 'omni-depth-dataset')}` (schema `{metadata.get('schema', 1)}`) |",
        f"| Storage | `{metadata.get('storage', 'symlink')}` |",
        f"| Teacher | `{teacher_name}` (`{teacher_rev}`) |",
        f"| Label grid | `{grid}` (`{grid_meta}`) |",
        f"| Process res | `{recipe.get('process_res', '?')}` (`sky_threshold={recipe.get('sky_threshold', '?')}`) |",
        f"| Target | {target} |",
        "",
        "## Splits",
        "",
        "| Split | Role | Count | Notes |",
        "|---|---|---:|---|",
    ]
    for split, count in counts.items():
        role = "train (pseudo-depth)" if split == "train" else ("selection validation" if split == "valid" else split)
        lines.append(f"| `{split}` | {role} | {count} | `{split}/depth.jsonl` |")

    if evaluation and evaluation.get("benchmarks"):
        bench_summary = ", ".join(f"`{k}` ({v.get('count', '?')})" for k, v in evaluation["benchmarks"].items())
        lines.append(f"| `evaluation.json` | held-out benchmarks (eval only) | — | {bench_summary} |")

    val_frac = split_recipe.get("val_fraction")
    if resolved.get("val"):
        split_note = f"explicit validation selection (`--val-selection {resolved['val']}`)"
    elif val_frac is not None:
        split_note = f"`val_fraction={val_frac}`"
    else:
        split_note = "validation split recorded in the counts above"
    lines.extend(["", f"- Split recipe: {split_note}, `seed={split_recipe.get('seed')}`"])
    duplicate_count = (report.get("exact_duplicates") or {}).get("count", 0)
    if duplicate_count:
        lines.append(
            f"- Exact duplicates: `{duplicate_count}` byte-identical source images dropped "
            "(the lowest image key of each pair is kept; pairs are listed in `report.json`)"
        )
    lines.append(f"- Train/val overlap: `{report.get('train_val_overlap', 0)}`")
    if report.get("eval_overlap") is not None:
        lines.append(f"- Eval overlap: `{report.get('eval_overlap')}`")
    low_cov = sum(
        len(info.get("depth_valid_fraction_below_0_1", []))
        for info in report.get("partitions", {}).values()
        if isinstance(info, dict)
    )
    lines.append(f"- Samples with `<10%` valid depth pixels: `{low_cov}` (kept, listed in `report.json`)")
    if metadata.get("detection_coverage"):
        lines.append(f"- Detection coverage: {metadata['detection_coverage']}")

    lines.extend(_inputs_section(metadata.get("inputs", [])))
    qname = shlex.quote(name)
    lines.extend(["", "## Reproducible commands", "", "```bash", _EXPORT_HOME, ""])
    lines.extend(_depth_commands(name, metadata, resolved, evaluation))
    lines.extend([
        "",
        "# Verify integrity and dry-run training",
        'omni data verify --root "$OMNI_DATA_HOME"',
        f'omni train depth --root "$OMNI_DATA_HOME" --collection {qname} --dry-run',
        f'omni train depth --root "$OMNI_DATA_HOME" --collection {qname} --output "$OMNI_DATA_HOME/runs/depth/{name}"',
        "```",
        "",
    ])
    return ("\n".join(lines)).encode("utf-8")


def detection_datacard(
    document: dict[str, Any],
    classes: dict[str, Any],
    *,
    min_instances: int | None = None,
    episodes: int | None = None,
) -> bytes:
    """Render a Markdown datacard for a published zero-shot or few-shot detection dataset.

    Args:
        document: Parsed ``dataset.json`` payload for ``omni-detection-dataset``.
        classes: Parsed ``classes.json`` payload with ``base`` and ``novel`` lists.
        min_instances: Optional ``--min-instances`` filter used during preparation.
        episodes: Optional ``--episodes`` count for few-shot builds.

    Returns:
        UTF-8 encoded Markdown bytes for ``DATACARD.md``.
    """
    name = str(document.get("name", "unknown"))
    protocol = str(document.get("protocol", "zsd"))
    counts = document.get("counts", {})
    splits = document.get("splits", {})
    sources = document.get("sources", {})
    coverage = document.get("annotation_coverage", {})
    split_recipe = document.get("split_recipe", {})
    base_classes = classes.get("base", [])
    novel_classes = classes.get("novel", [])
    shots_note = f" (`shots={document.get('shots')}`)" if document.get("shots") else ""

    if sources.get("valid", {}).get("selection"):
        split_note = f"explicit validation selection (`--val-selection {sources['valid']['selection']}`)"
    elif split_recipe.get("val_fraction") is not None:
        split_note = f"`val_fraction={split_recipe['val_fraction']}`"
    else:
        split_note = "validation split recorded in the counts below"
    lines = [
        f"# Dataset Card: `{name}`",
        "",
        "## Overview",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Kind | `{document.get('kind', 'omni-detection-dataset')}` (schema `{document.get('schema', 2)}`) |",
        f"| Protocol | `{protocol}`{shots_note} |",
        f"| Storage | `{document.get('storage', 'symlink')}` |",
        f"| Classes | `{len(base_classes)}` base, `{len(novel_classes)}` novel |",
        f"| Seed | `{document.get('seed', 42)}` ({split_note}) |",
        f"| Generalized test | `{coverage.get('generalized_test', False)}` |",
        f"| Known novel boxes in base | `{coverage.get('known_novel_boxes_in_base', 0)}` (dropped from train/valid) |",
        "",
        "## Splits",
        "",
        "| Split | Role | Count | Index |",
        "|---|---|---:|---|",
    ]
    for split, count in counts.items():
        meta = splits.get(split, {})
        role = meta.get("role", "few-shot partition" if split in {"support", "query"} else split)
        index = meta.get("index", f"{split}.jsonl")
        lines.append(f"| `{split}` | {role} | {count} | `{index}` |")

    if coverage.get("limitations"):
        lines.extend(["", f"- **Limitations:** {coverage['limitations']}"])

    lines.extend(["", "## Sources", ""])
    for role, src in sources.items():
        sha = str(src.get("manifest_sha256", ""))[:12]
        lines.append(f"- `{role}`: `{src.get('selection')}` (`{src.get('dataset')}`, sha256 `{sha}`)")

    if novel_classes:
        preview = ", ".join(f"`{c}`" for c in novel_classes[:20])
        more = f" (+{len(novel_classes) - 20} more)" if len(novel_classes) > 20 else ""
        lines.extend(["", f"## Novel classes ({len(novel_classes)})", "", f"{preview}{more}"])

    qname = shlex.quote(name)
    lines.extend(["", "## Reproducible commands", "", "```bash", _EXPORT_HOME, ""])
    lines.extend(_detection_commands(name, document, min_instances, episodes))
    lines.extend([
        "",
        "# Verify integrity, audit leakage, and dry-run training",
        'omni data verify --root "$OMNI_DATA_HOME"',
        f'omni data audit --root "$OMNI_DATA_HOME" --name {qname}',
        f'omni train detect --root "$OMNI_DATA_HOME" --dataset {qname} --dry-run',
        f'omni train detect --root "$OMNI_DATA_HOME" --dataset {qname}'
        f' --output "$OMNI_DATA_HOME/runs/detection/{name}"',
        "```",
        "",
    ])
    return ("\n".join(lines)).encode("utf-8")


def standard_datacard(
    name: str,
    metadata: dict[str, Any],
    *,
    categories: int | None = None,
) -> bytes:
    """Render a Markdown datacard for a published standard COCO-format dataset.

    Args:
        name: Published dataset directory name.
        metadata: Metadata dict written to ``dataset.json``.
        categories: Optional count of merged categories.

    Returns:
        UTF-8 encoded Markdown bytes for ``DATACARD.md``.
    """
    splits = metadata.get("splits", {})
    recipe = metadata.get("split_recipe", {})
    selections = metadata.get("selections", [])
    task = metadata.get("task", "standard")
    proto = metadata.get("protocol", "supervised")
    kind_desc = f"`{task}` (`{proto}`, schema `{metadata.get('schema', 1)}`)"
    fracs = f"val_fraction={recipe.get('val_fraction')}, test_fraction={recipe.get('test_fraction')}"

    lines = [
        f"# Dataset Card: `{name}`",
        "",
        "## Overview",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Kind | {kind_desc} |",
        f"| Storage | `{metadata.get('storage', 'symlink')}` |",
        f"| Seed | `{recipe.get('seed', 42)}` (`{fracs}`) |",
    ]
    if categories is not None:
        lines.append(f"| Categories | `{categories}` |")
    lines.extend([
        "",
        "## Splits",
        "",
        "| Split | Images | Annotations | Index |",
        "|---|---:|---:|---|",
    ])
    for split, info in splits.items():
        imgs, anns = info.get("images", 0), info.get("annotations", 0)
        lines.append(f"| `{split}` | {imgs} | {anns} | `{split}/_annotations.coco.json` |")

    if selections:
        lines.extend(["", "## Sources", ""])
        for sel in selections:
            sha = str(sel.get("sha256", ""))[:12]
            lines.append(f"- `{sel.get('split')}`: `{sel.get('path')}` (`{sel.get('dataset')}`, sha256 `{sha}`)")

    flags = {"train": "--train-selection", "valid": "--val-selection", "test": "--test-selection"}
    cmd = ["omni data prepare standard", '--root "$OMNI_DATA_HOME"', f"--name {shlex.quote(name)}"]
    for sel in selections:
        flag = flags.get(str(sel.get("split")))
        if flag and sel.get("path"):
            cmd.append(f"{flag} {shlex.quote(str(sel['path']))}")
    if recipe.get("val_fraction") is not None:
        cmd.append(f"--val-fraction {recipe['val_fraction']}")
    if recipe.get("test_fraction") is not None:
        cmd.append(f"--test-fraction {recipe['test_fraction']}")
    cmd.append(f"--seed {recipe.get('seed', 42)} --storage {metadata.get('storage', 'symlink')}")

    lines.extend([
        "",
        "## Reproducible commands",
        "",
        "```bash",
        _EXPORT_HOME,
        "",
        " \\\n  ".join(cmd),
        "",
        'omni data verify --root "$OMNI_DATA_HOME"',
        "```",
        "",
    ])
    return ("\n".join(lines)).encode("utf-8")


def _infer_depth_selections(metadata: dict[str, Any], root: Path | None) -> dict[str, str]:
    """Infer CLI selection and label-set arguments from depth dataset inputs.

    Args:
        metadata: Parsed ``dataset.json`` metadata.
        root: Optional data root (unused, kept for signature symmetry).

    Returns:
        Mapping of role keys to selection or label-set identifiers.
    """
    _ = root
    found: dict[str, str] = {}
    extras: list[str] = []
    for item in metadata.get("inputs", []):
        path = str(item.get("path", ""))
        parts = Path(path).parts
        if len(parts) >= 4 and parts[0] == "labels" and parts[1] == "depth":
            found["label_set"] = parts[2]
        elif len(parts) >= 4 and parts[0] == "selections":
            sel = f"{parts[1]}/{parts[2]}"
            if "train" not in found:
                found["train"] = sel
            else:
                extras.append(sel)
    if extras:
        found["extras"] = " ".join(shlex.quote(x) for x in extras)
    return found


def _inputs_section(inputs: list[dict[str, Any]]) -> list[str]:
    """Format recorded input manifest records as Markdown bullets.

    Args:
        inputs: List of input manifest dicts from ``dataset.json``.

    Returns:
        Markdown lines for the Sources section.
    """
    if not inputs:
        return []
    lines = ["", "## Sources", ""]
    for item in inputs:
        lines.append(f"- `{item.get('path')}` (sha256 `{str(item.get('sha256', ''))[:12]}`)")
    return lines


def _depth_commands(
    name: str,
    metadata: dict[str, Any],
    resolved: dict[str, str],
    evaluation: dict[str, Any] | None,
) -> list[str]:
    """Build reproducible CLI commands for a depth dataset.

    Args:
        name: Dataset name.
        metadata: Parsed ``dataset.json`` metadata.
        resolved: Selection and label-set names keyed by role.
        evaluation: Optional ``evaluation.json`` payload.

    Returns:
        Shell command lines.
    """
    split_recipe = metadata.get("split_recipe", {})
    cmd = ["omni data prepare depth", '--root "$OMNI_DATA_HOME"', f"--name {shlex.quote(name)}"]
    if resolved.get("train"):
        cmd.append(f"--train-selection {shlex.quote(resolved['train'])}")
    if resolved.get("val"):
        cmd.append(f"--val-selection {shlex.quote(resolved['val'])}")
    elif split_recipe.get("val_fraction") is not None:
        cmd.append(f"--val-fraction {split_recipe['val_fraction']} --seed {split_recipe.get('seed', 42)}")
    if resolved.get("test"):
        cmd.append(f"--test-selection {shlex.quote(resolved['test'])}")
    if resolved.get("extras"):
        cmd.append(f"--extra-selection {resolved['extras']}")
    if resolved.get("label_set"):
        cmd.append(f"--label-set {shlex.quote(resolved['label_set'])}")
    else:
        # Without a label set the teacher re-runs, so the recipe must be reproduced too.
        cmd.append("--auto-label")
        recipe = metadata.get("depth_recipe", {})
        for flag, key in (
            ("--process-res", "process_res"),
            ("--label-size", "label_size"),
            ("--storage-dtype", "storage_dtype"),
            ("--precision", "precision"),
            ("--sky-threshold", "sky_threshold"),
        ):
            if recipe.get(key) is not None:
                cmd.append(f"{flag} {recipe[key]}")
    if evaluation and evaluation.get("benchmarks"):
        evals = " ".join(f"eval/{k}" for k in evaluation["benchmarks"])
        cmd.append(f"# --eval-selection {evals}  (adjust to your eval selection names)")
    cmd.append(f"--storage {metadata.get('storage', 'symlink')}")
    return [" \\\n  ".join(cmd)]


def _detection_commands(
    name: str,
    document: dict[str, Any],
    min_instances: int | None,
    episodes: int | None,
) -> list[str]:
    """Build reproducible CLI commands for a detection dataset.

    Args:
        name: Dataset name.
        document: Parsed ``dataset.json`` document.
        min_instances: Optional ``--min-instances`` value.
        episodes: Optional ``--episodes`` value.

    Returns:
        Shell command lines.
    """
    sources = document.get("sources", {})
    split_recipe = document.get("split_recipe", {})
    protocol = str(document.get("protocol", "fsod"))
    if protocol == "zsd" and sources.get("train", {}).get("selection"):
        cmd = [
            "omni data prepare lvis",
            '--root "$OMNI_DATA_HOME"',
            f"--name {shlex.quote(name)}",
            f"--train-selection {shlex.quote(sources['train']['selection'])}",
        ]
        if sources.get("valid", {}).get("selection"):
            cmd.append(f"--val-selection {shlex.quote(sources['valid']['selection'])}")
        elif split_recipe.get("val_fraction") is not None:
            cmd.append(f"--val-fraction {split_recipe['val_fraction']}")
        if sources.get("eval", {}).get("selection"):
            cmd.append(f"--eval-selection {shlex.quote(sources['eval']['selection'])}")
        if document.get("annotation_coverage", {}).get("generalized_test"):
            cmd.append("--generalized")
        cmd.append(f"--seed {document.get('seed', 42)} --storage {document.get('storage', 'symlink')}")
        return [" \\\n  ".join(cmd)]
    cmd = [
        "omni data prepare detection",
        '--root "$OMNI_DATA_HOME"',
        f"--protocol {shlex.quote(protocol)}",
        f"--name {shlex.quote(name)}",
    ]
    if sources.get("base", {}).get("selection"):
        cmd.append(f"--base-selection {shlex.quote(sources['base']['selection'])}")
    if sources.get("novel", {}).get("selection"):
        cmd.append(f"--novel-selection {shlex.quote(sources['novel']['selection'])}")
    if sources.get("valid", {}).get("selection"):
        cmd.append(f"--val-selection {shlex.quote(sources['valid']['selection'])}")
    elif split_recipe.get("val_fraction") is not None:
        cmd.append(f"--val-fraction {split_recipe['val_fraction']}")
    if protocol == "fsod" and document.get("shots") is not None:
        cmd.append(f"--shots {document['shots']}")
    if episodes:
        cmd.append(f"--episodes {episodes}")
    if min_instances is not None:
        cmd.append(f"--min-instances {min_instances}")
    cmd.append(f"--seed {document.get('seed', 42)} --storage {document.get('storage', 'symlink')}")
    return [" \\\n  ".join(cmd)]
