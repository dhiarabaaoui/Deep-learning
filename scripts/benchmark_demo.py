"""Measure cold load, warm latency and memory for the TouNum demo."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time


parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
parser.add_argument("--iterations", type=int, default=2)
args = parser.parse_args()
if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import psutil  # noqa: E402
from PIL import Image  # noqa: E402
import tensorflow as tf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.inference import ModelManager  # noqa: E402
from demo.pipeline import TouNumPipeline  # noqa: E402


def rss_mib() -> float:
    return psutil.Process().memory_info().rss / 1024**2


def main() -> None:
    image_path = ROOT / "demo" / "web" / "examples" / "photo_02.png"
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    memory_before = rss_mib()
    manager = ModelManager()
    load_started = time.perf_counter()
    load_milestones = {}
    for name in ["classifier", "denoiser", "captioner"]:
        step_started = time.perf_counter()
        _ = getattr(manager, name)
        load_milestones[name] = {
            "seconds": time.perf_counter() - step_started,
            "rss_mib": rss_mib(),
        }
    load_seconds = time.perf_counter() - load_started

    pipeline = TouNumPipeline(manager)
    durations = []
    components = []
    with Image.open(image_path) as source:
        image = source.copy()
    for _ in range(args.iterations):
        result = pipeline.run(
            image,
            denoise_mode="simulate_gaussian",
            noise_sigma=0.15,
            generate_caption=True,
        )
        durations.append(result.total_time_ms)
        components.append(
            {
                "classification_ms": result.classification["inference_time_ms"],
                "denoising_ms": result.denoising["inference"]["inference_time_ms"],
                "captioning_ms": result.captioning["total_time_ms"],
            }
        )

    gpu_memory = None
    if tf.config.list_physical_devices("GPU"):
        try:
            info = tf.config.experimental.get_memory_info("GPU:0")
            gpu_memory = {key: value / 1024**2 for key, value in info.items()}
        except Exception as exc:
            gpu_memory = {"unavailable": type(exc).__name__}

    report = {
        "requested_device": args.device,
        "tensorflow": tf.__version__,
        "visible_gpu": [device.name for device in tf.config.list_physical_devices("GPU")],
        "iterations": args.iterations,
        "cold_load_seconds": load_seconds,
        "load_milestones": load_milestones,
        "memory_before_mib": memory_before,
        "memory_after_mib": rss_mib(),
        "memory_delta_mib": rss_mib() - memory_before,
        "warm_total_ms": durations,
        "warm_total_mean_ms": statistics.mean(durations),
        "warm_total_median_ms": statistics.median(durations),
        "components": components,
        "gpu_memory_mib": gpu_memory,
    }
    output = ROOT / "artifacts" / f"demo_benchmark_{args.device}.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
