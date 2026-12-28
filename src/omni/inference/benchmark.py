"""Latency and throughput benchmarks for tensor inference path groups and runtimes."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from omni.inference.export import artifact_path, export_paths
from omni.inference.wrappers import (
    build_path_module,
    make_inputs,
    normalize_groups,
    resolve_dtype,
    wrapper_input_names,
)
from omni.models.rfdetr import OmniRFDETR, tensor_path_names

#: Runtimes compared by :func:`benchmark_paths`.
RUNTIMES: tuple[str, ...] = ("raw", "compile", "torchscript", "onnx", "tensorrt")
DEFAULT_RUNTIMES: tuple[str, ...] = ("raw", "compile", "torchscript", "onnx")
PARITY_TOLERANCE = 2e-2
APPROX_PARITY_TOLERANCE = 0.75


def benchmark_paths(
    model: OmniRFDETR,
    *,
    groups: Sequence[Sequence[str] | str] = (("depth",), ("zsd",)),
    runtimes: Sequence[str] = DEFAULT_RUNTIMES,
    device: str | torch.device | None = None,
    batch_sizes: Sequence[int] = (1,),
    dynamic_batch: bool = False,
    num_classes: int = 1203,
    warmup: int = 10,
    iterations: int = 50,
    export_dir: Path | None = None,
    compile_mode: str = "default",
    opset: int = 17,
    dtype: str = "fp32",
) -> dict[str, Any]:
    """Benchmark one or more inference path groups across selected runtimes.

    Forward model computation is timed on preprocessed synthetic tensors; image
    decoding, text encoding, thresholding, NMS and output resizing are excluded.

    Args:
        model: Combined or single-head ``OmniRFDETR`` instance.
        groups: Path groups; each group is benchmarked as one graph.
        runtimes: Subset of :data:`RUNTIMES`.
        device: Device for PyTorch runtimes; defaults to the model device.
        batch_sizes: Batch sizes to benchmark.
        dynamic_batch: Use/export dynamic-batch artifacts instead of static ones.
        num_classes: Placeholder prompt vocabulary size.
        warmup: Warmup calls before timing each configuration.
        iterations: Timed calls per configuration.
        export_dir: Directory for TorchScript/ONNX artifacts; required for those runtimes.
        compile_mode: ``torch.compile`` mode.
        opset: ONNX export opset.
        dtype: Inference precision (``fp32``, ``fp16`` or ``bf16``).

    Returns:
        JSON-serializable benchmark report with one row per
        ``(paths, runtime, batch_size)``.

    Raises:
        ValueError: If arguments are invalid or serialized runtimes lack ``export_dir``.
    """
    first_param = next(model.parameters())
    original_device = first_param.device
    original_dtype = first_param.dtype
    dtype_name, target_dtype = resolve_dtype(dtype)
    normalized_groups, chosen_runtimes, sizes, target_device, export_root = _benchmark_setup(
        model,
        groups=groups,
        runtimes=runtimes,
        device=device,
        batch_sizes=batch_sizes,
        dynamic_batch=dynamic_batch,
        num_classes=num_classes,
        warmup=warmup,
        iterations=iterations,
        export_dir=export_dir,
        opset=opset,
        dtype=dtype_name,
    )
    rows: list[dict[str, Any]] = []
    use_autocast = target_dtype == torch.bfloat16
    wrapper_dtype = torch.float32 if use_autocast else target_dtype
    try:
        for paths in normalized_groups:
            wrapper = build_path_module(model, paths).to(device=target_device, dtype=wrapper_dtype).eval()
            input_names = wrapper_input_names(paths)
            output_names = tensor_path_names(paths)
            inputs_by_batch = {
                size: make_inputs(
                    paths,
                    batch_size=size,
                    resolution=int(model.config.resolution),
                    num_classes=num_classes,
                    device=target_device,
                    dtype=wrapper_dtype,
                    seed=size,
                )
                for size in sizes
            }
            references: dict[int, tuple[Tensor, ...]] = {}
            reference_errors: dict[int, str] = {}
            for size, inputs in inputs_by_batch.items():
                try:
                    references[size] = _reference_outputs(
                        wrapper, inputs, autocast_dtype=target_dtype if use_autocast else None, device=target_device
                    )
                except Exception as exc:
                    reference_errors[size] = f"{type(exc).__name__}: {exc}"
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            onnx_provider = _onnx_provider(target_device) if "onnx" in chosen_runtimes else None
            cpu_references: dict[int, tuple[Tensor, ...]] = {}
            if (
                onnx_provider == "CPUExecutionProvider"
                and target_device.type != "cpu"
                and target_dtype == torch.float32
            ):
                wrapper.to(device="cpu", dtype=target_dtype)
                try:
                    for size in sizes:
                        if size not in references:
                            continue
                        cpu_inputs = make_inputs(
                            paths,
                            batch_size=size,
                            resolution=int(model.config.resolution),
                            num_classes=num_classes,
                            device="cpu",
                            dtype=target_dtype,
                            seed=size,
                        )
                        cpu_references[size] = _reference_outputs(wrapper, cpu_inputs)
                finally:
                    wrapper.to(device=target_device, dtype=target_dtype)
            artifact_cache: dict[tuple[str, Path], Any] = {}
            for runtime in chosen_runtimes:
                compiled, runtime_error = _prepare_compile(
                    runtime, wrapper, compile_mode, dynamic=bool(dynamic_batch or len(sizes) > 1)
                )
                for size, inputs in inputs_by_batch.items():
                    if size in reference_errors:
                        reference: tuple[Tensor, ...] = ()
                        row_error: Exception | None = RuntimeError(f"eager reference failed: {reference_errors[size]}")
                    else:
                        reference = (
                            cpu_references[size]
                            if runtime == "onnx" and onnx_provider == "CPUExecutionProvider" and size in cpu_references
                            else references[size]
                        )
                        row_error = runtime_error
                    settings = {
                        "export_root": export_root,
                        "paths": paths,
                        "batch_size": size,
                        "dynamic_batch": dynamic_batch,
                        "target_device": target_device,
                        "dtype": dtype_name,
                        "warmup": warmup,
                        "iterations": iterations,
                        "artifact_cache": artifact_cache,
                    }
                    row = _run_row(
                        runtime,
                        wrapper=wrapper,
                        compiled=compiled,
                        runtime_error=row_error,
                        inputs=inputs,
                        reference=reference,
                        input_names=input_names,
                        output_names=output_names,
                        settings=settings,
                    )
                    rows.append(row)
            artifact_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        model.to(device=original_device, dtype=original_dtype)
    return {
        "schema": 1,
        "kind": "omni-inference-benchmark",
        "model": {
            "variant": model.variant,
            "resolution": int(model.config.resolution),
            "prompt_logit_scale": model.prompt_logit_scale,
            "prompt_logit_bias": model.prompt_logit_bias,
        },
        "settings": {
            "device": str(target_device),
            "dtype": dtype_name,
            "runtimes": list(chosen_runtimes),
            "groups": [list(group) for group in normalized_groups],
            "batch_sizes": list(sizes),
            "dynamic_batch": bool(dynamic_batch),
            "num_classes": int(num_classes),
            "warmup": int(warmup),
            "iterations": int(iterations),
            "compile_mode": compile_mode,
            "parity_tolerance": PARITY_TOLERANCE,
            "approximate_parity_tolerance": APPROX_PARITY_TOLERANCE,
            "export_dir": str(export_root) if export_root is not None else None,
        },
        "results": rows,
    }


def _benchmark_setup(
    model: OmniRFDETR,
    *,
    groups: Sequence[Sequence[str] | str],
    runtimes: Sequence[str],
    device: str | torch.device | None,
    batch_sizes: Sequence[int],
    dynamic_batch: bool,
    num_classes: int,
    warmup: int,
    iterations: int,
    export_dir: Path | None,
    opset: int,
    dtype: str,
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], tuple[int, ...], torch.device, Path | None]:
    """Validate benchmark options, export needed artifacts and return normalized settings."""
    normalized_groups = normalize_groups(groups)
    chosen_runtimes = tuple(dict.fromkeys(runtimes))
    if not chosen_runtimes or any(runtime not in RUNTIMES for runtime in chosen_runtimes):
        raise ValueError(f"Runtimes must be a nonempty subset of {RUNTIMES}.")
    sizes = tuple(dict.fromkeys(int(size) for size in batch_sizes))
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError("batch_sizes must contain positive integers.")
    if num_classes < 1 or opset < 1 or warmup < 0 or iterations < 1:
        raise ValueError("num_classes, opset and iterations must be positive; warmup must be nonnegative.")
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    model.to(target_device)
    model.eval()
    serialized_list: list[str] = []
    if "torchscript" in chosen_runtimes:
        serialized_list.append("torchscript")
    if "onnx" in chosen_runtimes or "tensorrt" in chosen_runtimes:
        serialized_list.append("onnx")
    serialized = tuple(serialized_list)
    export_root = Path(export_dir).expanduser().resolve() if export_dir is not None else None
    if serialized and export_root is None:
        raise ValueError("export_dir is required when benchmarking torchscript, onnx or tensorrt.")
    if serialized and export_root is not None:
        need_static_onnx = "tensorrt" in chosen_runtimes
        if need_static_onnx and dynamic_batch:
            non_trt = tuple(fmt for fmt in serialized if fmt != "onnx" or "onnx" in chosen_runtimes)
            if non_trt:
                export_paths(
                    model,
                    export_root,
                    groups=normalized_groups,
                    formats=non_trt,
                    batch_sizes=(),
                    dynamic_batch=True,
                    num_classes=num_classes,
                    opset=opset,
                    dtype=dtype,
                )
            export_paths(
                model,
                export_root,
                groups=normalized_groups,
                formats=("onnx",),
                batch_sizes=sizes,
                dynamic_batch=False,
                num_classes=num_classes,
                opset=opset,
                dtype=dtype,
            )
        else:
            export_paths(
                model,
                export_root,
                groups=normalized_groups,
                formats=serialized,
                batch_sizes=() if dynamic_batch else sizes,
                dynamic_batch=dynamic_batch,
                num_classes=num_classes,
                opset=opset,
                dtype=dtype,
            )
    return normalized_groups, chosen_runtimes, sizes, target_device, export_root


def _reference_outputs(
    wrapper: Any,
    inputs: tuple[Tensor, ...],
    *,
    autocast_dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> tuple[Tensor, ...]:
    """Run the eager wrapper once and move detached outputs to CPU for parity checks."""
    with torch.inference_mode():
        if autocast_dtype is not None and device is not None:
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
                return tuple(value.detach().cpu() for value in wrapper(*inputs))
        return tuple(value.detach().cpu() for value in wrapper(*inputs))


def _import_onnxruntime() -> Any:
    """Import ONNX Runtime and preload bundled CUDA/cuDNN/TensorRT libraries when present."""
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        pass
    import onnxruntime as ort

    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception:  # pragma: no cover - optional GPU runtime libraries
            pass
    return ort


def _onnx_provider(device: torch.device) -> str | None:
    """Return the preferred ONNX Runtime provider name for a target device."""
    try:
        ort = _import_onnxruntime()
    except ImportError:
        return None
    available = ort.get_available_providers()
    if device.type == "cuda" and "CUDAExecutionProvider" in available:
        return "CUDAExecutionProvider"
    return "CPUExecutionProvider"


def _prepare_compile(
    runtime: str, wrapper: Any, compile_mode: str, *, dynamic: bool
) -> tuple[Any, Exception | None]:
    """Build a compiled callable if requested, capturing backend errors for result rows."""
    if runtime != "compile":
        return None, None
    compile_fn = getattr(torch, "compile", None)
    if not callable(compile_fn):
        return None, RuntimeError("torch.compile is unavailable in this PyTorch build.")
    try:
        return compile_fn(wrapper, mode=compile_mode, dynamic=dynamic), None
    except Exception as exc:  # pragma: no cover - backend dependent
        return None, exc


def _run_row(
    runtime: str,
    *,
    wrapper: Any,
    compiled: Any,
    runtime_error: Exception | None,
    inputs: tuple[Tensor, ...],
    reference: tuple[Tensor, ...],
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Run parity and timing for one path-group/runtime/batch configuration."""
    row: dict[str, Any] = {
        "paths": list(settings["paths"]),
        "runtime": runtime,
        "batch_size": settings["batch_size"],
        "status": "failed",
        "error": None,
        "artifact": None,
        "provider": None,
        "parity_max_abs_diff": None,
        "parity_mean_rel_error": None,
        "latency_ms": None,
        "latency_ms_per_image": None,
        "throughput_img_s": None,
    }
    try:
        if runtime_error is not None:
            raise runtime_error
        if runtime in {"onnx", "tensorrt"} and torch.cuda.is_available():
            torch.cuda.empty_cache()
        callback, parity_callback, synchronize, provider, artifact = _make_callback(
            runtime,
            wrapper=wrapper,
            compiled=compiled,
            inputs=inputs,
            input_names=input_names,
            output_names=output_names,
            export_root=settings["export_root"],
            paths=settings["paths"],
            batch_size=settings["batch_size"],
            dynamic_batch=settings["dynamic_batch"],
            target_device=settings["target_device"],
            dtype=settings["dtype"],
            artifact_cache=settings["artifact_cache"],
        )
        with torch.inference_mode():
            outputs = parity_callback()
        tolerance = (
            PARITY_TOLERANCE
            if runtime in {"raw", "torchscript"} and settings["dtype"] == "fp32"
            else APPROX_PARITY_TOLERANCE
        )
        parity_ok, diff, relative = _parity(reference, outputs, tolerance=tolerance)
        if not parity_ok:
            raise ValueError(
                f"{runtime} parity differs from eager output by {diff:.6g} "
                f"(mean relative error {relative:.6g}, tolerance {tolerance})."
            )
        timing, throughput = _measure(
            callback,
            warmup=settings["warmup"],
            iterations=settings["iterations"],
            batch_size=settings["batch_size"],
            synchronize=synchronize,
        )
        row.update(
            status="ok",
            artifact=artifact,
            provider=provider,
            parity_max_abs_diff=diff,
            parity_mean_rel_error=relative,
            latency_ms=timing,
            latency_ms_per_image=timing["median"] / settings["batch_size"],
            throughput_img_s=throughput,
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return row


def _make_callback(
    runtime: str,
    *,
    wrapper: Any,
    compiled: Any,
    inputs: tuple[Tensor, ...],
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    export_root: Path | None,
    paths: Sequence[str],
    batch_size: int,
    dynamic_batch: bool,
    target_device: torch.device,
    dtype: str,
    artifact_cache: dict[tuple[str, Path], Any],
) -> tuple[Callable[[], Any], Callable[[], Any], bool, str | None, str | None]:
    """Build timed/parity callables and metadata for one runtime configuration."""
    _, target_dtype = resolve_dtype(dtype)
    use_autocast = target_dtype == torch.bfloat16
    if runtime == "raw":
        if use_autocast:
            def run_raw_amp() -> Any:
                with torch.amp.autocast(device_type=target_device.type, dtype=target_dtype):
                    return wrapper(*inputs)
            return run_raw_amp, run_raw_amp, target_device.type == "cuda", None, None
        call = lambda: wrapper(*inputs)  # noqa: E731
        return call, call, target_device.type == "cuda", None, None
    if runtime == "compile":
        assert compiled is not None
        if use_autocast:
            def run_compile_amp() -> Any:
                with torch.amp.autocast(device_type=target_device.type, dtype=target_dtype):
                    return compiled(*inputs)
            return run_compile_amp, run_compile_amp, target_device.type == "cuda", None, None
        call = lambda: compiled(*inputs)  # noqa: E731
        return call, call, target_device.type == "cuda", None, None
    if export_root is None:
        raise ValueError("export_dir is required for serialized runtimes.")
    batch_label: int | str = batch_size if runtime == "tensorrt" or not dynamic_batch else "dynamic"
    serialized_format = "torchscript" if runtime == "torchscript" else "onnx"
    path = artifact_path(export_root, paths, serialized_format, batch_label, dtype=dtype)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {runtime} artifact: {path}")
    artifact = path.relative_to(export_root).as_posix()
    cache_key = (runtime, path)
    if runtime == "torchscript":
        module = artifact_cache.get(cache_key)
        if module is None:
            module = torch.jit.load(str(path), map_location=target_device)  # type: ignore[no-untyped-call]
            module.eval()
            artifact_cache[cache_key] = module
        ts_inputs = tuple(value.to(dtype=target_dtype) for value in inputs)
        call = lambda: module(*ts_inputs)  # noqa: E731
        return call, call, target_device.type == "cuda", None, artifact
    try:
        ort = _import_onnxruntime()
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(f"Install onnxruntime to benchmark the {runtime} runtime.") from exc
    session = _onnx_session(ort, runtime, path, export_root, target_device, artifact_cache)
    active = session.get_providers()[0]
    if active in {"CUDAExecutionProvider", "TensorrtExecutionProvider"} and target_device.type == "cuda":
        bound_call, parity_call = _onnx_io_binding(session, input_names, output_names, inputs, target_device)
        return bound_call, parity_call, True, active, artifact
    feeds = {name: value.detach().cpu().numpy() for name, value in zip(input_names, inputs, strict=True)}
    call = lambda: session.run(list(output_names), feeds)  # noqa: E731
    return call, call, active in {"CUDAExecutionProvider", "TensorrtExecutionProvider"}, active, artifact


def _onnx_session(
    ort: Any,
    runtime: str,
    path: Path,
    export_root: Path,
    target_device: torch.device,
    artifact_cache: dict[tuple[str, Path], Any],
) -> Any:
    """Load or reuse an ONNX Runtime session for CUDA, CPU or TensorRT."""
    cache_key = (runtime, path)
    session = artifact_cache.get(cache_key)
    if session is not None:
        return session
    available = ort.get_available_providers()
    providers: list[Any]
    if runtime == "tensorrt":
        if target_device.type != "cuda" or "TensorrtExecutionProvider" not in available:
            raise RuntimeError("TensorrtExecutionProvider requires CUDA and the tensorrt extra.")
        trt_cache = export_root / "trt_cache"
        trt_cache.mkdir(parents=True, exist_ok=True)
        providers = [
            (
                "TensorrtExecutionProvider",
                {"trt_engine_cache_enable": True, "trt_engine_cache_path": str(trt_cache)},
            ),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    elif target_device.type == "cuda" and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), providers=providers)
    artifact_cache[cache_key] = session
    return session


def _onnx_io_binding(
    session: Any,
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    inputs: tuple[Tensor, ...],
    target_device: torch.device,
) -> tuple[Callable[[], Any], Callable[[], Any]]:
    """Bind CUDA tensors directly to an ONNX Runtime session to avoid host-device copies."""
    device_id = int(target_device.index or 0)
    contiguous_inputs = tuple(value.to(dtype=torch.float32).contiguous() for value in inputs)
    io_binding = session.io_binding()
    for name, tensor in zip(input_names, contiguous_inputs, strict=True):
        io_binding.bind_input(
            name=name,
            device_type="cuda",
            device_id=device_id,
            element_type=np.float32,
            shape=tuple(tensor.shape),
            buffer_ptr=int(tensor.data_ptr()),
        )
    for name in output_names:
        io_binding.bind_output(name=name, device_type="cuda", device_id=device_id)

    def run_bound() -> None:
        _ = contiguous_inputs
        session.run_with_iobinding(io_binding)

    def run_parity() -> list[Any]:
        _ = contiguous_inputs
        session.run_with_iobinding(io_binding)
        return list(io_binding.copy_outputs_to_cpu())

    return run_bound, run_parity


def _parity(reference: Sequence[Tensor], outputs: Any, *, tolerance: float) -> tuple[bool, float, float]:
    """Compare eager and runtime outputs using finite max and mean-relative errors."""
    if len(outputs) != len(reference):
        raise ValueError(f"Expected {len(reference)} outputs, got {len(outputs)}.")
    worst = 0.0
    worst_relative = 0.0
    consistent = True
    for expected, actual in zip(reference, outputs, strict=True):
        actual_tensor = actual if isinstance(actual, Tensor) else torch.from_numpy(np.asarray(actual))
        if tuple(actual_tensor.shape) != tuple(expected.shape):
            raise ValueError(
                f"Output shape mismatch: expected {tuple(expected.shape)}, got {tuple(actual_tensor.shape)}."
            )
        expected_cpu = expected.detach().float().cpu()
        actual_cpu = actual_tensor.detach().float().cpu()
        consistent = consistent and bool(torch.isfinite(actual_cpu).all())
        difference = (expected_cpu - actual_cpu).abs()
        if difference.numel():
            worst = max(worst, float(difference.max().item()))
            mean_diff = float(difference.mean().item())
            scale = max(float(expected_cpu.abs().mean().item()), 1e-6)
            relative = mean_diff / scale
            worst_relative = max(worst_relative, relative)
            consistent = consistent and relative <= tolerance
    return consistent, worst, worst_relative


def _measure(
    callback: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    batch_size: int,
    synchronize: bool,
) -> tuple[dict[str, float], float]:
    """Measure per-call latency statistics and image throughput."""
    with torch.inference_mode():
        for _ in range(warmup):
            callback()
        if synchronize:
            torch.cuda.synchronize()
        samples: list[float] = []
        started_all = time.perf_counter()
        for _ in range(iterations):
            if synchronize:
                torch.cuda.synchronize()
            started = time.perf_counter()
            callback()
            if synchronize:
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - started) * 1000.0)
        elapsed = time.perf_counter() - started_all
    ordered = sorted(samples)
    p90_index = min(len(ordered) - 1, max(0, math.ceil(0.9 * len(ordered)) - 1))
    timing = {
        "mean": float(statistics.fmean(ordered)),
        "median": float(statistics.median(ordered)),
        "p90": float(ordered[p90_index]),
    }
    throughput = float(batch_size * iterations / elapsed) if elapsed > 0 else float("inf")
    return timing, throughput
