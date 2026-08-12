"""Real-image and guardrail checks for the deployable TouNum demo."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.inference import common  # noqa: E402
from demo.pipeline import TouNumPipeline  # noqa: E402


def main() -> None:
    example_dir = ROOT / "demo" / "web" / "examples"
    photo_path = example_dir / "photo_02.png"
    non_photo_path = example_dir / "non_photo_01.png"
    assert photo_path.exists() and non_photo_path.exists()

    pipeline = TouNumPipeline()
    with Image.open(photo_path) as image:
        photo_result = pipeline.run(
            image.copy(),
            denoise_mode="simulate_gaussian",
            noise_sigma=0.15,
            generate_caption=True,
        )
    assert photo_result.classification["label"] == "Photo"
    assert not photo_result.stopped_after_classification
    assert photo_result.degraded_image is not None
    assert photo_result.restored_image is not None
    assert photo_result.captioning and photo_result.captioning["caption"]
    assert photo_result.denoising["objective_comparison_available"]
    for section in ["noisy_metrics", "restored_metrics", "gains"]:
        assert all(
            math.isfinite(float(value))
            for value in photo_result.denoising[section].values()
        )

    with Image.open(non_photo_path) as image:
        non_photo_result = pipeline.run(
            image.copy(), denoise_mode="none", generate_caption=True
        )
    assert non_photo_result.classification["label"] == "Non-photo"
    assert non_photo_result.stopped_after_classification
    assert non_photo_result.captioning is None
    assert non_photo_result.restored_image is None

    with Image.open(non_photo_path) as image:
        forced_result = pipeline.run(
            image.copy(),
            denoise_mode="none",
            force_non_photo=True,
            generate_caption=False,
        )
    assert not forced_result.stopped_after_classification
    assert forced_result.captioning is None
    assert forced_result.warnings

    for invalid_mode, invalid_sigma in [("unknown", 0.15), ("none", 0.31)]:
        try:
            with Image.open(photo_path) as image:
                pipeline.run(
                    image.copy(),
                    denoise_mode=invalid_mode,
                    noise_sigma=invalid_sigma,
                )
        except ValueError:
            pass
        else:
            raise AssertionError("Une configuration invalide aurait dû être refusée.")

    previous_limit = common.MAX_IMAGE_PIXELS
    try:
        common.MAX_IMAGE_PIXELS = 100
        try:
            pipeline.run(Image.new("RGB", (11, 10)), denoise_mode="none")
        except ValueError as exc:
            assert "Image trop grande" in str(exc)
        else:
            raise AssertionError("La limite de pixels aurait dû être appliquée.")
    finally:
        common.MAX_IMAGE_PIXELS = previous_limit

    report = {
        "status": "passed",
        "photo_case": {
            "path": str(photo_path),
            "classification": photo_result.classification,
            "caption": photo_result.captioning["caption"],
            "denoising": photo_result.denoising,
            "total_time_ms": photo_result.total_time_ms,
        },
        "non_photo_case": {
            "path": str(non_photo_path),
            "classification": non_photo_result.classification,
            "stopped": non_photo_result.stopped_after_classification,
        },
        "guardrails": [
            "invalid_mode",
            "invalid_sigma",
            "pixel_limit",
            "non_photo_stop",
            "explicit_force",
        ],
    }
    output = ROOT / "artifacts" / "demo_pipeline_test_report.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
