"""Keras layer ที่เขียนเอง (M7) — import ไฟล์นี้ก่อนโหลดโมเดลที่ใช้ layer เหล่านี้ (`keras.models.load_model`)"""
from __future__ import annotations

import keras
from keras import layers, ops


@keras.saving.register_keras_serializable(package="thai_cod")
class AttentionPooling(layers.Layer):
    """Additive attention pooling (Bahdanau-style) บน output ของ RNN

    score_t = v · tanh(W h_t + b) → α = softmax(score) เฉพาะตำแหน่งที่ไม่ใช่ padding → c = Σ α_t h_t
    return_attention=True คืน (c, α) เพื่อใช้แสดงว่าโมเดลให้น้ำหนักคำไหน
    """

    def __init__(self, units: int = 64, return_attention: bool = False, **kw):
        super().__init__(**kw)
        self.units, self.return_attention = units, return_attention
        self.supports_masking = True

    def build(self, input_shape):
        d = input_shape[-1]
        self.W = self.add_weight(name="W", shape=(d, self.units), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.units,), initializer="zeros")
        self.v = self.add_weight(name="v", shape=(self.units, 1), initializer="glorot_uniform")

    def call(self, h, mask=None):
        score = ops.squeeze(ops.matmul(ops.tanh(ops.matmul(h, self.W) + self.b), self.v), -1)   # (batch, T)
        if mask is not None:
            score = ops.where(mask, score, ops.full_like(score, -1e9))
        alpha = ops.softmax(score, axis=-1)
        c = ops.sum(h * ops.expand_dims(alpha, -1), axis=1)
        return (c, alpha) if self.return_attention else c

    def compute_mask(self, inputs, mask=None):
        return None

    def compute_output_shape(self, input_shape):
        c = (input_shape[0], input_shape[-1])
        return (c, (input_shape[0], input_shape[1])) if self.return_attention else c

    def get_config(self):
        return {**super().get_config(), "units": self.units, "return_attention": self.return_attention}
