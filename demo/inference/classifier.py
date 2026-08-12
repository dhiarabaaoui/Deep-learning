"""Photo / non-photo inference using the selected L1 MobileNetV2 model."""

from __future__ import annotations

import time
from threading import Lock

import numpy as np
from PIL import Image
import tensorflow as tf

from .common import normalize_rgb, resolve_model_file


class PhotoClassifier:
    def __init__(self, config: dict):
        self.config = config
        self.threshold = float(config["threshold"])
        self.input_size = tuple(config["input_size"])
        self.model = tf.keras.models.load_model(
            resolve_model_file(config), compile=False
        )
        self._lock = Lock()

    def predict(self, image: Image.Image) -> dict:
        image = normalize_rgb(image)
        resized = image.resize(self.input_size[::-1], Image.Resampling.LANCZOS)
        batch = np.asarray(resized, dtype=np.float32)[None]
        started = time.perf_counter()
        with self._lock:
            probability = float(
                self.model(batch, training=False).numpy().reshape(-1)[0]
            )
        elapsed_ms = 1000.0 * (time.perf_counter() - started)
        return {
            "label": "Photo" if probability >= self.threshold else "Non-photo",
            "photo_probability": probability,
            "non_photo_probability": 1.0 - probability,
            "threshold": self.threshold,
            "model": self.config["model"],
            "inference_time_ms": elapsed_ms,
        }
