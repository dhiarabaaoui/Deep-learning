"""Thread-safe lazy registry for all demo models."""

from __future__ import annotations

from threading import Lock

import tensorflow as tf

from .captioner import ImageCaptioner
from .classifier import PhotoClassifier
from .common import load_registry
from .denoiser import GaussianDenoiser


class ModelManager:
    def __init__(self):
        self.registry = load_registry()
        self._classifier = None
        self._denoiser = None
        self._captioner = None
        self._load_lock = Lock()

    @property
    def classifier(self) -> PhotoClassifier:
        if self._classifier is None:
            with self._load_lock:
                if self._classifier is None:
                    self._classifier = PhotoClassifier(self.registry["l1"])
        return self._classifier

    @property
    def denoiser(self) -> GaussianDenoiser:
        if self._denoiser is None:
            with self._load_lock:
                if self._denoiser is None:
                    self._denoiser = GaussianDenoiser(self.registry["l2"])
        return self._denoiser

    @property
    def captioner(self) -> ImageCaptioner:
        if self._captioner is None:
            with self._load_lock:
                if self._captioner is None:
                    self._captioner = ImageCaptioner(self.registry["l3"])
        return self._captioner

    def runtime(self) -> dict:
        return {
            "tensorflow": tf.__version__,
            "gpu": [device.name for device in tf.config.list_physical_devices("GPU")],
            "loaded": {
                "l1": self._classifier is not None,
                "l2": self._denoiser is not None,
                "l3": self._captioner is not None,
            },
        }

    def warmup(self) -> dict:
        _ = self.classifier
        _ = self.denoiser
        _ = self.captioner
        return self.runtime()
