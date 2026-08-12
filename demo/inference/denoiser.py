"""Gaussian denoising inference using the selected L2 autoencoder."""

from __future__ import annotations

import time
from threading import Lock

import numpy as np
from PIL import Image
import tensorflow as tf

from .common import normalize_rgb, resolve_model_file


class GaussianDenoiser:
    def __init__(self, config: dict):
        self.config = config
        self.input_size = tuple(config["input_size"])
        self.training_sigma = float(config["training_sigma"])
        self.model = tf.keras.models.load_model(
            resolve_model_file(config), compile=False
        )
        self._lock = Lock()

    @staticmethod
    def add_noise(image: Image.Image, sigma: float, seed: int = 42) -> Image.Image:
        image = normalize_rgb(image)
        array = np.asarray(image, dtype=np.float32) / 255.0
        noise = np.random.default_rng(seed).normal(0.0, float(sigma), array.shape)
        noisy = np.clip(array + noise, 0.0, 1.0)
        return Image.fromarray(np.round(noisy * 255.0).astype(np.uint8), mode="RGB")

    def restore(self, image: Image.Image) -> tuple[Image.Image, dict]:
        image = normalize_rgb(image)
        original_size = image.size
        resized = image.resize(self.input_size[::-1], Image.Resampling.LANCZOS)
        batch = np.asarray(resized, dtype=np.float32)[None] / 255.0
        started = time.perf_counter()
        with self._lock:
            restored = self.model(batch, training=False).numpy()[0]
        elapsed_ms = 1000.0 * (time.perf_counter() - started)
        restored = np.clip(restored, 0.0, 1.0)
        output = Image.fromarray(
            np.round(restored * 255.0).astype(np.uint8), mode="RGB"
        ).resize(original_size, Image.Resampling.LANCZOS)
        return output, {
            "model": self.config["model"],
            "training_sigma": self.training_sigma,
            "inference_time_ms": elapsed_ms,
        }

    @staticmethod
    def quality_metrics(reference: Image.Image, candidate: Image.Image) -> dict:
        reference = normalize_rgb(reference)
        candidate = normalize_rgb(candidate).resize(reference.size, Image.Resampling.LANCZOS)
        ref = np.asarray(reference, dtype=np.float32)[None] / 255.0
        cand = np.asarray(candidate, dtype=np.float32)[None] / 255.0
        ref_tensor = tf.convert_to_tensor(ref)
        cand_tensor = tf.convert_to_tensor(cand)
        mae = float(tf.reduce_mean(tf.abs(ref_tensor - cand_tensor)).numpy())
        psnr = float(tf.image.psnr(ref_tensor, cand_tensor, max_val=1.0).numpy()[0])
        ssim = float(tf.image.ssim(ref_tensor, cand_tensor, max_val=1.0).numpy()[0])
        return {"mae": mae, "psnr_db": psnr, "ssim": ssim}
