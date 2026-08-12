"""FastAPI server for the premium TouNum web experience."""

from __future__ import annotations

import base64
from io import BytesIO
import os
from pathlib import Path
from threading import Lock
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = int(os.getenv("TOUNUM_MAX_IMAGE_PIXELS", "25000000"))
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
PIPELINE = None
PIPELINE_LOCK = Lock()
INFERENCE_LOCK = Lock()


def _pipeline():
    """Import TensorFlow and create the model registry only on first inference."""
    global PIPELINE
    if PIPELINE is None:
        with PIPELINE_LOCK:
            if PIPELINE is None:
                from demo.pipeline import TouNumPipeline

                PIPELINE = TouNumPipeline()
    return PIPELINE


def _normalize_rgb(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image trop grande: {image.width}×{image.height}. "
            f"Maximum autorisé: {MAX_IMAGE_PIXELS:,} pixels."
        )
    return image.convert("RGB")


class AnalyzeRequest(BaseModel):
    image_data: str
    denoise_mode: Literal["none", "simulate_gaussian", "restore_uploaded"] = (
        "simulate_gaussian"
    )
    noise_sigma: float = Field(default=0.15, ge=0.0, le=0.30)
    force_non_photo: bool = False
    generate_caption: bool = True


class ImageRequest(BaseModel):
    image_data: str


class DenoiseRequest(ImageRequest):
    mode: Literal["simulate_gaussian", "restore_uploaded"] = "simulate_gaussian"
    noise_sigma: float = Field(default=0.15, ge=0.0, le=0.30)


def _decode_image(data_url: str) -> Image.Image:
    try:
        header, encoded = data_url.split(",", 1)
    except ValueError as exc:
        raise ValueError("Le fichier envoyé n’est pas une image valide.") from exc
    if not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("Format d’image non pris en charge.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError("L’image encodée est invalide.") from exc
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("L’image dépasse la limite de 12 Mo.")
    try:
        with Image.open(BytesIO(raw)) as source:
            source.load()
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Impossible de lire cette image.") from exc


def _encode_image(image: Image.Image | None) -> str | None:
    if image is None:
        return None
    stream = BytesIO()
    image.save(stream, format="WEBP", quality=90, method=4)
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{encoded}"


app = FastAPI(
    title="TouNum Vision Lab",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_UPLOAD_BYTES * 2:
        return JSONResponse({"detail": "Requête trop volumineuse."}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(self)"
    return response


@app.get("/api/health")
def health() -> dict:
    runtime = (
        PIPELINE.manager.runtime()
        if PIPELINE is not None
        else {
            "tensorflow": None,
            "gpu": [],
            "loaded": {"l1": False, "l2": False, "l3": False},
        }
    )
    return {"status": "healthy", "runtime": runtime}


@app.post("/api/analyze")
def analyze(payload: AnalyzeRequest) -> dict:
    try:
        image = _decode_image(payload.image_data)
        with INFERENCE_LOCK:
            pipeline = _pipeline()
            result = pipeline.run(
                image=image,
                denoise_mode=payload.denoise_mode,
                noise_sigma=payload.noise_sigma,
                force_non_photo=payload.force_non_photo,
                generate_caption=payload.generate_caption,
            )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": result.status,
        "classification": result.classification,
        "denoising": result.denoising,
        "captioning": result.captioning,
        "stopped_after_classification": result.stopped_after_classification,
        "total_time_ms": result.total_time_ms,
        "warnings": result.warnings,
        "images": {
            "original": _encode_image(result.original_image),
            "degraded": _encode_image(result.degraded_image),
            "restored": _encode_image(result.restored_image),
        },
        "runtime": pipeline.manager.runtime(),
    }


@app.post("/api/classify")
def classify(payload: ImageRequest) -> dict:
    """Run L1 only, without loading or invoking L2/L3."""
    try:
        image = _decode_image(payload.image_data)
        started = time.perf_counter()
        with INFERENCE_LOCK:
            classification = _pipeline().manager.classifier.predict(image)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "ok",
        "classification": classification,
        "image": _encode_image(image),
        "total_time_ms": 1000.0 * (time.perf_counter() - started),
    }


@app.post("/api/denoise")
def denoise(payload: DenoiseRequest) -> dict:
    """Run L2 only on its own input image."""
    try:
        original = _normalize_rgb(_decode_image(payload.image_data))
        started = time.perf_counter()
        with INFERENCE_LOCK:
            if payload.mode == "simulate_gaussian":
                pipeline = _pipeline()
                degraded = pipeline.manager.denoiser.add_noise(
                    original, payload.noise_sigma
                )
                restored, inference = pipeline.manager.denoiser.restore(degraded)
                noisy_metrics = pipeline.manager.denoiser.quality_metrics(
                    original, degraded
                )
                restored_metrics = pipeline.manager.denoiser.quality_metrics(
                    original, restored
                )
                metrics = {
                    "objective_comparison_available": True,
                    "gains": {
                        "mae_reduction": noisy_metrics["mae"]
                        - restored_metrics["mae"],
                        "psnr_gain_db": restored_metrics["psnr_db"]
                        - noisy_metrics["psnr_db"],
                        "ssim_gain": restored_metrics["ssim"]
                        - noisy_metrics["ssim"],
                    },
                }
            else:
                degraded = None
                restored, inference = _pipeline().manager.denoiser.restore(original)
                metrics = {"objective_comparison_available": False, "gains": None}
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "ok",
        "mode": payload.mode,
        "images": {
            "original": _encode_image(original),
            "degraded": _encode_image(degraded),
            "restored": _encode_image(restored),
        },
        "metrics": metrics,
        "inference": inference,
        "total_time_ms": 1000.0 * (time.perf_counter() - started),
    }


@app.post("/api/caption")
def caption(payload: ImageRequest) -> dict:
    """Run L3 only, without classifying or restoring the image first."""
    try:
        image = _normalize_rgb(_decode_image(payload.image_data))
        started = time.perf_counter()
        with INFERENCE_LOCK:
            captioning = _pipeline().manager.captioner.caption(image)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "ok",
        "captioning": captioning,
        "image": _encode_image(image),
        "total_time_ms": 1000.0 * (time.perf_counter() - started),
    }


app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    social_image = str(request.base_url).rstrip("/") + "/assets/og.png"
    return HTMLResponse(html.replace("__OG_IMAGE_URL__", social_image))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "demo.server:app",
        host=os.getenv("DEMO_SERVER_NAME", "0.0.0.0"),
        port=int(os.getenv("PORT", os.getenv("DEMO_SERVER_PORT", "7860"))),
        workers=1,
    )
