from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_utils import canonical_config_hash, environment_lines, file_sha256, git_commit, read_yaml, utc_timestamp, write_json
from scripts.model_profiling import build_profile_generator, inference_scope, parameter_counts, profile_identity


def benchmark_inference(generator, sample, *, warmup, iterations):
    device = sample.device
    is_cuda = device.type == "cuda"
    with torch.inference_mode():
        for _ in range(warmup):
            generator(sample)
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        latencies = []
        for _ in range(iterations):
            started = time.perf_counter()
            generator(sample)
            if is_cuda:
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - started) * 1000.0)

    mean_latency = statistics.fmean(latencies)
    return {
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "mean_latency_ms": mean_latency,
        "std_latency_ms": statistics.pstdev(latencies),
        "fps": 1000.0 / mean_latency,
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if is_cuda else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark complete generator inference, including dense PINN prior generation, without DataLoader time.")
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--untrained", action="store_true", help="Explicit random-weight engineering diagnostic only")
    parser.add_argument("--method-config", type=Path, default=Path("configs/methods/rthgan_manuscript.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/rthgan_manuscript_profile_512.yaml"))
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", default="cuda", help="CUDA device for GPU benchmarking or cpu for a CPU diagnostic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=Path("results/complexity"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use a CPU or CUDA device")
    is_cuda = device.type == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for an engineering diagnostic.")
    if args.warmup < 1 or args.iterations < 2:
        raise ValueError("Use at least one warm-up and two measured iterations")
    method = read_yaml(args.method_config)
    if args.input_size < 1:
        raise ValueError("input-size must be positive")
    if is_cuda:
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    model_config = read_yaml(args.model_config)
    generator = build_profile_generator(method, model_config, device, args.checkpoint)
    name, architecture = profile_identity(generator, method["method"])
    sample_generator = torch.Generator(device=device).manual_seed(args.seed)
    sample = torch.rand(1, 3, args.input_size, args.input_size, generator=sample_generator, device=device)
    if method["method"] != "rthgan_manuscript":
        sample = sample * 2 - 1
    timings = benchmark_inference(generator, sample, warmup=args.warmup, iterations=args.iterations)
    scope = "untrained_engineering_diagnostic" if args.untrained else "checkpoint_benchmark"
    if not is_cuda and not args.untrained:
        scope = "checkpoint_cpu_diagnostic"
    payload = {
        "schema_version": 3,
        "method": method["method"],
        "display_name": method["display_name"],
        "architecture": architecture,
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "checkpoint_sha256": file_sha256(args.checkpoint) if args.checkpoint else None,
        "weights": "random_initialization" if args.untrained else "checkpoint",
        "evaluation_scope": scope,
        "model_config_hash": canonical_config_hash(model_config) if args.untrained else None,
        "seed": args.seed,
        "device": str(device),
        "cpu_threads": torch.get_num_threads() if not is_cuda else None,
        **parameter_counts(generator),
        **inference_scope(generator),
        "input_shape": [1, 3, args.input_size, args.input_size],
        **timings,
        "environment": environment_lines(device),
        "git_commit": git_commit(),
        "timestamp": utc_timestamp(),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / f"{name}_inference.json"
    write_json(output, payload)
    print(output)


if __name__ == "__main__":
    main()
