"""Shared image and artifact helpers for demo inference."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


DEMO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = DEMO_ROOT / "models"
MAX_IMAGE_PIXELS = int(os.getenv("TOUNUM_MAX_IMAGE_PIXELS", "25000000"))
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def model_dir() -> Path:
    return Path(os.getenv("TOUNUM_MODEL_DIR", str(DEFAULT_MODEL_DIR))).expanduser().resolve()


def load_registry() -> dict[str, Any]:
    path = Path(os.getenv("TOUNUM_MODEL_REGISTRY", str(DEMO_ROOT / "model_registry.json")))
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_rgb(image: Image.Image) -> Image.Image:
    if image is None:
        raise ValueError("Aucune image fournie.")
    image = ImageOps.exif_transpose(image)
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image trop grande: {image.width}×{image.height}. "
            f"Maximum autorisé: {MAX_IMAGE_PIXELS:,} pixels."
        )
    return image.convert("RGB")


def resolve_model_file(entry: dict[str, Any], key: str = "file") -> Path:
    path = model_dir() / entry[key]
    if not path.exists():
        raise FileNotFoundError(
            f"Artefact absent: {path}. Exécuter `python scripts/export_demo_models.py`."
        )
    expected = entry.get(f"{key}_sha256") or entry.get("sha256")
    if expected and sha256(path).lower() != str(expected).lower():
        raise RuntimeError(f"Empreinte SHA-256 invalide pour {path.name}.")
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
