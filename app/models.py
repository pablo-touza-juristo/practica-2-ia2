from functools import lru_cache
from pathlib import Path
from typing import Dict, Any
import json
import tempfile
import zipfile

import tensorflow as tf
import keras
from keras import layers
from keras import utils as keras_utils


class MultiHeadSelfAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads=8, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embedding dimension = {embed_dim} should be divisible by number of heads = {num_heads}"
            )
        self.proj_dim = embed_dim // num_heads
        self.query_dense = layers.Dense(embed_dim)
        self.key_dense = layers.Dense(embed_dim)
        self.value_dense = layers.Dense(embed_dim)
        self.combine_heads = layers.Dense(embed_dim)

    def attention(self, query, key, value):
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights

    def separate_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.proj_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        query = self.separate_heads(query, batch_size)
        key = self.separate_heads(key, batch_size)
        value = self.separate_heads(value, batch_size)
        attention, _weights = self.attention(query, key, value)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(attention, (batch_size, -1, self.embed_dim))
        output = self.combine_heads(concat_attention)
        return output


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = MultiHeadSelfAttention(embed_dim, num_heads)
        self.ffn = keras.Sequential(
            [layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim)],
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=None):
        attn_output = self.att(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)


class SafeEmbedding(layers.Embedding):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)

    @classmethod
    def from_config(cls, config):
        config.pop("quantization_config", None)
        return super().from_config(config)


CUSTOM_OBJECTS = {
    "MultiHeadSelfAttention": MultiHeadSelfAttention,
    "TransformerBlock": TransformerBlock,
    "Embedding": SafeEmbedding,
}

keras_utils.get_custom_objects().update(CUSTOM_OBJECTS)


@lru_cache(maxsize=8)
def load_model(model_path: str):
    sanitized_path = sanitize_keras_model_file(model_path)
    return keras.models.load_model(
        sanitized_path,
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )


@lru_cache(maxsize=8)
def sanitize_keras_model_file(model_path: str) -> str:
    if not model_path.endswith(".keras"):
        return model_path

    with zipfile.ZipFile(model_path, "r") as zf:
        with zf.open("config.json") as config_file:
            config = json.load(config_file)

        cleaned = sanitize_keras_config(config)
        cleaned_config = cleaned.get("config", {})
        for key in ("input_layers", "output_layers"):
            value = cleaned_config.get(key)
            if isinstance(value, list) and value and isinstance(value[0], str):
                cleaned_config[key] = [value]

        tmp = tempfile.NamedTemporaryFile(suffix=".keras", delete=False)
        tmp.close()

        with zipfile.ZipFile(tmp.name, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
            for info in zf.infolist():
                if info.filename == "config.json":
                    out_zf.writestr(info.filename, json.dumps(cleaned))
                else:
                    out_zf.writestr(info, zf.read(info.filename))

    return tmp.name


INITIALIZER_NAME_MAP = {
    "Orthogonal": "orthogonal",
    "GlorotUniform": "glorot_uniform",
    "Zeros": "zeros",
    "RandomUniform": "random_uniform",
}


def sanitize_keras_config(payload: Any) -> Any:
    if isinstance(payload, dict):
        if payload.get("module", "").startswith("keras.initializers") and "class_name" in payload:
            return INITIALIZER_NAME_MAP.get(payload["class_name"], payload["class_name"].lower())

        payload = {
            k: sanitize_keras_config(v)
            for k, v in payload.items()
            if k not in {"quantization_config", "shared_object_id"}
        }
        return payload
    if isinstance(payload, list):
        return [sanitize_keras_config(item) for item in payload]
    return payload


def resolve_model_paths(model_dir: Path) -> Dict[str, Path]:
    return {
        "LSTM": model_dir / "LSTM" / "best_LSTM_Heavy_dim752.keras",
        "GRU": model_dir / "GRU" / "best_GRU_Light_dim312.keras",
        "Transformer": model_dir / "TRANSFORMER" / "best_Transformer_Heavy_dim312.keras",
    }
