"""English image captioning with the selected L3 ViT/Transformer model."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from threading import Lock

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.text import tokenizer_from_json

from .common import model_dir, normalize_rgb, resolve_model_file


os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _ensure_chunked_vit_model(model_path: str) -> None:
    """Reassemble the Vercel-only ViT checkpoint on first L3 request."""
    target_dir = Path(model_path)
    target_file = target_dir / "tf_model.h5"
    if target_file.exists():
        return
    chunks_dir = os.getenv("VIT_CHUNKS_PATH")
    if not chunks_dir:
        return
    chunks = sorted(Path(chunks_dir).glob("vitpart-*"))
    if not chunks:
        raise FileNotFoundError(f"Morceaux ViT introuvables dans {chunks_dir}.")
    target_dir.mkdir(parents=True, exist_ok=True)
    temporary = target_file.with_suffix(".h5.part")
    with temporary.open("wb") as output:
        for chunk in chunks:
            with chunk.open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    output.write(block)
    temporary.replace(target_file)


class TokenPositionEmbedding(layers.Layer):
    def __init__(self, vocab_size, max_length, dimension, **kwargs):
        super().__init__(**kwargs)
        self.token_embedding = layers.Embedding(vocab_size, dimension, mask_zero=True)
        self.position_embedding = layers.Embedding(max_length, dimension)

    def call(self, tokens):
        positions = tf.range(tf.shape(tokens)[1])
        return self.token_embedding(tokens) + self.position_embedding(positions)


class TransformerDecoderBlock(layers.Layer):
    def __init__(self, dimension, heads, dropout, **kwargs):
        super().__init__(**kwargs)
        self.self_attention = layers.MultiHeadAttention(
            num_heads=heads, key_dim=dimension // heads, dropout=dropout
        )
        self.cross_attention = layers.MultiHeadAttention(
            num_heads=heads, key_dim=dimension // heads, dropout=dropout
        )
        self.ffn = keras.Sequential(
            [
                layers.Dense(4 * dimension, activation="gelu"),
                layers.Dropout(dropout),
                layers.Dense(dimension),
            ]
        )
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.norm3 = layers.LayerNormalization()
        self.dropout = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        tokens, visual = inputs
        length = tf.shape(tokens)[1]
        causal_mask = tf.linalg.band_part(
            tf.ones((length, length), dtype=tf.bool), -1, 0
        )
        x = self.norm1(
            tokens
            + self.dropout(
                self.self_attention(
                    tokens, tokens, attention_mask=causal_mask, training=training
                ),
                training=training,
            )
        )
        x = self.norm2(
            x
            + self.dropout(
                self.cross_attention(x, visual, training=training), training=training
            )
        )
        return self.norm3(
            x + self.dropout(self.ffn(x, training=training), training=training)
        )


def build_decoder(vocab_size: int, caption_length: int) -> keras.Model:
    visual_input = keras.Input(shape=(196, 768), name="visual_features")
    token_input = keras.Input(
        shape=(caption_length - 1,), dtype=tf.int32, name="tokens"
    )
    visual = layers.Dense(256, name="visual_projection")(visual_input)
    x = TokenPositionEmbedding(
        vocab_size, caption_length - 1, 256, name="token_position_embedding"
    )(token_input)
    for index in range(2):
        x = TransformerDecoderBlock(
            256, 4, 0.30, name=f"decoder_block_{index}"
        )([x, visual])
    logits = layers.Dense(vocab_size, name="token_logits")(x)
    return keras.Model([visual_input, token_input], logits, name="vit_transformer")


class ImageCaptioner:
    def __init__(self, config: dict):
        self.config = config
        tokenizer_path = resolve_model_file(config, "tokenizer_file")
        text_config_path = resolve_model_file(config, "text_config_file")
        self.tokenizer = tokenizer_from_json(tokenizer_path.read_text(encoding="utf-8"))
        text_config = json.loads(text_config_path.read_text(encoding="utf-8"))
        self.vocab_size = int(text_config["vocab_size"])
        self.caption_length = int(text_config["caption_length"])
        self.pad_id = int(text_config["pad_id"])
        self.start_id = int(text_config["start_id"])
        self.end_id = int(text_config["end_id"])
        self.no_repeat_ngram = int(config.get("no_repeat_ngram", 3))
        self.max_token_repetitions = int(config.get("max_token_repetitions", 3))

        from transformers import TFViTModel

        model_name = os.getenv("VIT_MODEL_PATH", config["encoder_model"])
        _ensure_chunked_vit_model(model_name)
        try:
            self.encoder = TFViTModel.from_pretrained(
                model_name, local_files_only=True
            )
        except OSError:
            self.encoder = TFViTModel.from_pretrained(model_name)
        self.encoder.trainable = False
        self.decoder = build_decoder(self.vocab_size, self.caption_length)
        self.decoder.load_weights(str(resolve_model_file(config)))
        self._lock = Lock()

    def _prepare_image(self, image: Image.Image) -> tf.Tensor:
        image = normalize_rgb(image)
        array = tf.convert_to_tensor(np.asarray(image), dtype=tf.float32)
        array = tf.image.resize_with_pad(array, 224, 224, antialias=True)
        array = (array / 255.0 - 0.5) / 0.5
        return tf.transpose(array, [2, 0, 1])[None]

    def _prepare_prefix(self, tokens: list[int]) -> np.ndarray:
        padded = np.full(
            (1, self.caption_length - 1), self.pad_id, dtype=np.int32
        )
        usable = tokens[: self.caption_length - 1]
        padded[0, : len(usable)] = usable
        return padded

    def _repeats_ngram(self, tokens: list[int], candidate: int) -> bool:
        n = self.no_repeat_ngram
        if n <= 0 or len(tokens) + 1 < n:
            return False
        proposed = tokens + [candidate]
        new_ngram = tuple(proposed[-n:])
        return any(
            tuple(proposed[index : index + n]) == new_ngram
            for index in range(len(proposed) - n)
        )

    def _candidate_allowed(self, tokens: list[int], candidate: int) -> bool:
        if candidate in {self.pad_id, self.start_id}:
            return False
        if candidate != self.end_id and tokens.count(candidate) >= self.max_token_repetitions:
            return False
        return not self._repeats_ngram(tokens, candidate)

    def _decode_greedy(self, feature: np.ndarray) -> tuple[str, bool]:
        tokens = [self.start_id]
        for _ in range(self.caption_length - 1):
            logits = self.decoder(
                [feature[None].astype(np.float32), self._prepare_prefix(tokens)],
                training=False,
            )
            position = min(len(tokens) - 1, self.caption_length - 2)
            scores = logits[0, position].numpy()
            for candidate in np.argsort(scores)[::-1]:
                candidate = int(candidate)
                if self._candidate_allowed(tokens, candidate):
                    break
            tokens.append(candidate)
            if candidate == self.end_id:
                break
        words = []
        ended = False
        for token in tokens[1:]:
            if token == self.end_id:
                ended = True
                break
            if token not in {self.pad_id, self.start_id}:
                words.append(self.tokenizer.index_word.get(token, "<unk>"))
        return " ".join(words), ended

    def caption(self, image: Image.Image) -> dict:
        image = normalize_rgb(image)
        started = time.perf_counter()
        with self._lock:
            feature_started = time.perf_counter()
            features = self.encoder(
                pixel_values=self._prepare_image(image), training=False
            ).last_hidden_state[:, 1:, :].numpy()[0]
            feature_ms = 1000.0 * (time.perf_counter() - feature_started)
            decode_started = time.perf_counter()
            caption, ended = self._decode_greedy(features)
            decode_ms = 1000.0 * (time.perf_counter() - decode_started)
        return {
            "caption": caption,
            "ended_with_end_token": ended,
            "strategy": "greedy",
            "model": "vit_transformer",
            "feature_extraction_time_ms": feature_ms,
            "captioning_time_ms": decode_ms,
            "total_time_ms": 1000.0 * (time.perf_counter() - started),
        }
