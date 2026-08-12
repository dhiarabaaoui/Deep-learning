"""Audit the existing full-run artifacts before building the online demo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]


def load_rgb(path: Path, size: tuple[int, int], scale: bool) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32)
    if scale:
        array /= 255.0
    return array[None]


def audit_l1(image_path: Path) -> dict:
    artifact = ROOT / "artifacts" / "deliverable1" / "full_run"
    checkpoint = artifact / "mobilenet_v2_best.keras"
    thresholds = json.loads((artifact / "thresholds.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(checkpoint, compile=False)
    prediction = float(model(load_rgb(image_path, (128, 128), scale=False), training=False).numpy().reshape(-1)[0])
    return {
        "status": "compatible",
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "model": "mobilenet_v2",
        "threshold": float(thresholds["mobilenet_v2"]),
        "sample_photo_probability": prediction,
    }


def audit_l2(image_path: Path) -> dict:
    artifact = ROOT / "artifacts" / "deliverable2" / "full_run"
    decision = list(__import__("csv").DictReader((artifact / "decision.csv").open(encoding="utf-8")))[0]
    selected_loss = json.loads((artifact / "selected_loss.json").read_text(encoding="utf-8"))["selected_loss"]
    checkpoint = artifact / f"autoencoder_{selected_loss}_best.keras"
    model = tf.keras.models.load_model(checkpoint, compile=False)
    restored = model(load_rgb(image_path, (128, 128), scale=True), training=False).numpy()
    assert restored.shape == (1, 128, 128, 3)
    assert np.isfinite(restored).all()
    return {
        "status": "compatible",
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "selected_loss": selected_loss,
        "decision": decision["decision"],
        "output_range": [float(restored.min()), float(restored.max())],
    }


def audit_l3(image_path: Path) -> dict:
    notebook = json.loads(
        (ROOT / "notebooks" / "03_image_captioning.ipynb").read_text(encoding="utf-8")
    )
    scope: dict = {}
    exec("".join(notebook["cells"][2]["source"]), scope)
    artifact = ROOT / "artifacts" / "deliverable3" / "full_run"
    scope.update(
        {
            "SEED": 42,
            "IMAGE_SIZE": 224,
            "EMBEDDING_DIM": 256,
            "LSTM_UNITS": 512,
            "TRANSFORMER_DIM": 256,
            "TRANSFORMER_HEADS": 4,
            "TRANSFORMER_LAYERS": 2,
            "DROPOUT": 0.30,
            "LENGTH_PENALTY": 0.7,
            "NO_REPEAT_NGRAM_SIZE": 3,
            "MAX_TOKEN_REPETITIONS": 3,
            "ARTIFACT_DIR": artifact,
            "FEATURE_CACHE_DIR": artifact / "features",
            "TRAIN_FEATURE_AUGMENTATION": False,
            "PAD_ID": 0,
            "OOV_ID": 1,
            "START_ID": 2,
            "END_ID": 3,
            "VOCAB_SIZE": 64,
            "CAPTION_LENGTH": 12,
        }
    )
    scope["normalize_caption"] = lambda text: " ".join(
        scope["re"].sub(r"[^a-z0-9' ]+", " ", text.lower().strip()).split()
    )
    encoder_source = "".join(notebook["cells"][10]["source"])
    encoder_source = encoder_source.replace("\nrun_storage_preflight()\n", "\n")
    exec(encoder_source, scope)
    exec("".join(notebook["cells"][12]["source"]), scope)
    exec("".join(notebook["cells"][14]["source"]), scope)
    build_source = "".join(notebook["cells"][16]["source"])
    exec(build_source[: build_source.index("def train_caption_model")], scope)
    exec("".join(notebook["cells"][18]["source"]), scope)
    exec("".join(notebook["cells"][28]["source"]), scope)
    result = scope["caption_image"](str(image_path))
    checkpoint = artifact / "vit_transformer_best.weights.h5"
    return {
        "status": "compatible",
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "experiment": result["experiment"],
        "strategy": result["strategy"],
        "sample_caption": result["caption"],
        "inference_time_ms": result["total_time_ms"],
    }


def main() -> None:
    manifest = ROOT / "artifacts" / "deliverable3" / "full_run" / "test_manifest.csv"
    first_line = manifest.read_text(encoding="utf-8").splitlines()[1]
    # The filepath is the second CSV column and contains no comma in this dataset.
    image_path = Path(first_line.split(",")[1])
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    report = {
        "tensorflow": tf.__version__,
        "gpu": [device.name for device in tf.config.list_physical_devices("GPU")],
        "sample_image": str(image_path),
        "l1": audit_l1(image_path),
        "l2": audit_l2(image_path),
        "l3": audit_l3(image_path),
    }
    output = ROOT / "artifacts" / "demo_artifact_audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
