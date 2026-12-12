import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
keras = pytest.importorskip("keras")
from layers import AttentionPooling  # noqa: E402


def _model():
    i = keras.Input((5,), dtype="int32")
    h = keras.layers.Embedding(10, 4, mask_zero=True)(i)
    c, a = AttentionPooling(3, return_attention=True)(h)
    return keras.Model(i, [c, a])


def test_attention_ignores_padding_and_sums_to_one():
    x = np.array([[3, 4, 5, 0, 0], [1, 2, 0, 0, 0]])
    _, a = _model().predict(x, verbose=0)
    assert np.allclose(a.sum(1), 1, atol=1e-5)
    assert np.allclose(a[0, 3:], 0, atol=1e-6) and np.allclose(a[1, 2:], 0, atol=1e-6)


def test_attention_layer_roundtrip(tmp_path):
    m = _model()
    p = tmp_path / "m.keras"
    m.save(p)
    m2 = keras.models.load_model(p)
    x = np.array([[3, 4, 5, 0, 0]])
    assert np.allclose(m.predict(x, verbose=0)[1], m2.predict(x, verbose=0)[1], atol=1e-6)
