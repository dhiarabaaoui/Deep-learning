"""Exercise the running TouNum FastAPI server with a real image."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    args = parser.parse_args()
    image_path = ROOT / "demo" / "web" / "examples" / "photo_02.png"
    mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    encoded_image = f"data:{mime};base64,{image_data}"

    def post(endpoint: str, body: dict) -> dict:
        request = urllib.request.Request(
            args.url.rstrip("/") + endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)

    classification = post("/api/classify", {"image_data": encoded_image})
    denoising = post(
        "/api/denoise",
        {"image_data": encoded_image, "mode": "simulate_gaussian", "noise_sigma": 0.15},
    )
    captioning = post("/api/caption", {"image_data": encoded_image})

    assert classification["classification"]["label"] == "Photo"
    assert all(denoising["images"][key] for key in ["original", "degraded", "restored"])
    assert denoising["metrics"]["objective_comparison_available"]
    assert captioning["captioning"]["caption"]
    report = {
        "status": "passed",
        "l1": {
            "classification": classification["classification"],
            "total_time_ms": classification["total_time_ms"],
        },
        "l2": {
            "images_returned": list(denoising["images"]),
            "gains": denoising["metrics"]["gains"],
            "total_time_ms": denoising["total_time_ms"],
        },
        "l3": {
            "caption": captioning["captioning"]["caption"],
            "total_time_ms": captioning["total_time_ms"],
        },
    }
    (ROOT / "artifacts" / "demo_http_test_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
