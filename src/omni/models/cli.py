"""``omni model`` CLI: package combined models, standalone adapters and upload."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from omni.models.card import GITHUB_URL


def add_parser(subparsers: Any) -> None:
    """Register ``omni model merge``, ``adapter`` and ``upload`` commands.

    Args:
        subparsers: Top-level argparse subparser group.
    """
    parser = subparsers.add_parser("model", help="Package and upload Omni model and adapter bundles")
    commands = parser.add_subparsers(dest="model_command", required=True)
    _add_merge_parser(commands)
    _add_adapter_parser(commands)
    _add_upload_parser(commands)


def run(args: argparse.Namespace) -> int:
    """Dispatch one ``omni model`` subcommand.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Process exit status.
    """
    try:
        if args.model_command == "merge":
            return _run_merge(args)
        if args.model_command == "adapter":
            return _run_adapter(args)
        if args.model_command == "upload":
            return _run_upload(args)
        raise ValueError(f"Unknown model command: {args.model_command!r}")
    except (ValueError, OSError, RuntimeError, ImportError, FileNotFoundError) as error:
        print(f"Model error: {error}", file=sys.stderr)
        return 1


def _add_common_bundle_arguments(parser: argparse.ArgumentParser) -> None:
    """Add dataset, provenance and linking flags shared by merge and adapter.

    Args:
        parser: ``merge`` or ``adapter`` subparser.
    """
    parser.add_argument("--variant", help="RF-DETR Seg variant; inferred from checkpoints when omitted")
    parser.add_argument("--base-weights", type=Path, help="Optional local RF-DETR Seg base checkpoint")
    parser.add_argument("--resolution", type=int, help="Optional square input resolution override")
    parser.add_argument("--dataset-link", action="append", default=[], metavar="LABEL=URL",
                        help="Dataset link to show on the model card; repeatable")
    parser.add_argument("--dataset-path", action="append", default=[], metavar="LABEL=PATH",
                        help="Dataset directory or dataset.json override for provenance snapshots; repeatable")
    parser.add_argument("--name", help="Bundle name shown on the card")
    parser.add_argument("--license", default="apache-2.0", help="Card license label")
    parser.add_argument("--hf-repo", help="Hugging Face repo id (owner/name) to link on the card")
    parser.add_argument("--repo-url", default=GITHUB_URL, help="GitHub repository URL shown on the card")
    parser.add_argument("--tag", action="append", default=[], help="Additional card tag; repeatable")


def _add_merge_parser(commands: Any) -> None:
    """Register the combined model bundle command.

    Args:
        commands: ``omni model`` subcommand group.
    """
    parser = commands.add_parser("merge", help="Merge checkpoints into a complete model folder with card and ONNX")
    parser.add_argument("--out", type=Path, required=True, help="New output model folder")
    parser.add_argument("--depth-checkpoint", type=Path, help="Trained depth-head checkpoint")
    parser.add_argument("--prompt-checkpoint", type=Path, help="Trained prompt-head checkpoint")
    parser.add_argument("--depth-run", type=Path, help="Optional depth run directory or run.json")
    parser.add_argument("--prompt-run", type=Path, help="Optional prompt run directory or run.json")
    parser.add_argument(
        "--depth-eval", action="append", type=Path, default=[], help="Depth eval dir/summary; repeatable"
    )
    parser.add_argument(
        "--prompt-eval", action="append", type=Path, default=[], help="Prompt eval dir/summary; repeatable"
    )
    parser.add_argument(
        "--include-base", action="store_true", help="Copy explicit --base-weights into checkpoints/base.pt"
    )
    parser.add_argument("--onnx", action=argparse.BooleanOptionalAction, default=True, help="Export fp32 ONNX")
    parser.add_argument("--paths", action="append", default=None,
                        help="ONNX path group; repeat for multiple graphs, comma-separate for one graph (default: all)")
    parser.add_argument("--onnx-batch-sizes", nargs="+", type=int, default=[], help="Static ONNX batch sizes")
    parser.add_argument("--dynamic-batch", action=argparse.BooleanOptionalAction, default=True,
                        help="Include a dynamic-batch ONNX graph")
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32", help="ONNX export dtype")
    parser.add_argument("--num-classes", type=int, default=1203, help="Placeholder prompt vocabulary size")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    _add_common_bundle_arguments(parser)


def _add_adapter_parser(commands: Any) -> None:
    """Register the standalone adapter bundle command.

    Args:
        commands: ``omni model`` subcommand group.
    """
    parser = commands.add_parser("adapter", help="Package one depth or prompt adapter as a standalone folder")
    parser.add_argument("--out", type=Path, required=True, help="New output adapter folder")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Depth-head or prompt-head checkpoint")
    parser.add_argument("--run", type=Path, help="Optional run directory or run.json")
    parser.add_argument("--eval", action="append", type=Path, default=[], help="Eval dir/summary; repeatable")
    _add_common_bundle_arguments(parser)


def _add_upload_parser(commands: Any) -> None:
    """Register the Hugging Face upload command.

    Args:
        commands: ``omni model`` subcommand group.
    """
    parser = commands.add_parser("upload", help="Upload a model or adapter folder to a Hugging Face model repo")
    parser.add_argument("bundle", type=Path, help="Bundle folder containing model.json or adapter.json")
    parser.add_argument("--repo-id", required=True, help="Hugging Face model repository id (owner/name)")
    parser.add_argument("--private", action="store_true", help="Create the repository as private")
    parser.add_argument("--revision", default=None, help="Optional target revision or branch")
    parser.add_argument("--commit-message", default=None, help="Optional commit message")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate and print the upload plan without writing/network"
    )


def _parse_mapping(values: list[str], label: str) -> dict[str, str]:
    """Parse repeatable ``KEY=VALUE`` flags into a dictionary.

    Args:
        values: Raw flag values.
        label: Flag name for error messages.

    Returns:
        Mapping of keys to values.

    Raises:
        ValueError: If a value lacks ``=`` or has an empty key/value.
    """
    result: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{label} expects KEY=VALUE, got {value!r}.")
        key, item = value.split("=", 1)
        key = key.strip()
        item = item.strip()
        if not key or not item:
            raise ValueError(f"{label} expects nonempty KEY=VALUE, got {value!r}.")
        result[key] = item
    return result


def _run_merge(args: argparse.Namespace) -> int:
    """Build a combined model bundle and print its manifest summary.

    Args:
        args: Parsed merge flags.

    Returns:
        Process exit status.
    """
    from omni.models.bundle import build_model_bundle

    paths = args.paths if args.paths else ["all"]
    manifest = build_model_bundle(
        args.out,
        depth_checkpoint=args.depth_checkpoint,
        prompt_checkpoint=args.prompt_checkpoint,
        variant=args.variant,
        weights=args.base_weights,
        resolution=args.resolution,
        depth_run=args.depth_run,
        prompt_run=args.prompt_run,
        depth_evals=args.depth_eval,
        prompt_evals=args.prompt_eval,
        dataset_links=_parse_mapping(args.dataset_link, "--dataset-link"),
        dataset_paths=_parse_mapping(args.dataset_path, "--dataset-path"),
        onnx=args.onnx,
        onnx_paths=paths,
        onnx_batch_sizes=args.onnx_batch_sizes,
        dynamic_batch=args.dynamic_batch,
        dtype=args.dtype,
        num_classes=args.num_classes,
        opset=args.opset,
        include_base=args.include_base,
        name=args.name,
        license=args.license,
        hf_repo=args.hf_repo,
        repo_url=args.repo_url,
        tags=args.tag,
    )
    _print_bundle_summary(manifest)
    return 0


def _run_adapter(args: argparse.Namespace) -> int:
    """Build a standalone adapter bundle and print its manifest summary.

    Args:
        args: Parsed adapter flags.

    Returns:
        Process exit status.
    """
    from omni.models.bundle import build_adapter_bundle

    manifest = build_adapter_bundle(
        args.out,
        checkpoint=args.checkpoint,
        variant=args.variant,
        weights=args.base_weights,
        resolution=args.resolution,
        run=args.run,
        evals=args.eval,
        dataset_links=_parse_mapping(args.dataset_link, "--dataset-link"),
        dataset_paths=_parse_mapping(args.dataset_path, "--dataset-path"),
        name=args.name,
        license=args.license,
        hf_repo=args.hf_repo,
        repo_url=args.repo_url,
        tags=args.tag,
    )
    _print_bundle_summary(manifest)
    return 0


def _run_upload(args: argparse.Namespace) -> int:
    """Upload a bundle or print its dry-run plan.

    Args:
        args: Parsed upload flags.

    Returns:
        Process exit status.
    """
    from omni.models.bundle import read_bundle_manifest
    from omni.models.upload import upload_bundle, upload_plan

    if args.dry_run:
        manifest = read_bundle_manifest(args.bundle)
        for line in upload_plan(manifest, args.repo_id):
            print(line)
        upload_bundle(args.bundle, repo_id=args.repo_id, dry_run=True)
        print("Dry run complete; no files were written and no network calls were made.")
        return 0
    summary = upload_bundle(
        args.bundle,
        repo_id=args.repo_id,
        private=args.private,
        revision=args.revision,
        commit_message=args.commit_message,
    )
    print(f"Uploaded {summary['files']} files ({summary['bytes'] / 2**20:.2f} MiB) to {summary['url']}")
    return 0


def _print_bundle_summary(manifest: dict[str, Any]) -> None:
    """Print a short summary of a newly built model or adapter bundle.

    Args:
        manifest: Written bundle manifest.
    """
    out_kind = "model" if manifest.get("kind") == "omni-model-bundle" else "adapter"
    print(f"Built Omni {out_kind} bundle: {manifest.get('name')}")
    if out_kind == "model":
        model = manifest.get("model", {})
        modes = ",".join(model.get("modes", []))
        print(f"  variant={model.get('variant')} resolution={model.get('resolution')} modes={modes}")
        onnx_entries = (manifest.get("onnx") or {}).get("entries") or []
        for entry in onnx_entries:
            print(f"  ONNX: {entry.get('file')} -> {', '.join(entry.get('output_names', []))}")
    else:
        adapter = manifest.get("adapter", {})
        print(f"  kind={adapter.get('kind')} variant={adapter.get('variant')} resolution={adapter.get('resolution')}")
    files = len(manifest.get("files", []))
    snapshots = len(manifest.get("provenance", {}).get("snapshot_files", []))
    print(f"  files={files} provenance_snapshots={snapshots}")
