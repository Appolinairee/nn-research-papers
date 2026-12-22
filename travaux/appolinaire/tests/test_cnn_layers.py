import numpy as np
import pytest

from src.cnn.layers import Conv1D, MaxPool1D, Flatten, ExpandDims
from src.core.backend import NumpyBackend


def _conv():
    return Conv1D(in_channels=3, out_channels=5, kernel_size=3, seed=0)


def test_conv1d_output_shape():
    conv = _conv()
    X = np.random.default_rng(0).normal(size=(2, 10, 3)).astype(np.float32)
    Y = conv.forward(X)
    assert Y.shape == (2, 8, 5)  # valid: 10 - 3 + 1


def test_conv1d_values_match_manual():
    conv = Conv1D(in_channels=1, out_channels=2, kernel_size=2, seed=0)
    X = np.arange(4, dtype=np.float32).reshape(1, 4, 1)  # steps 0,1,2,3
    # W[k, c=0, f]: k=0 -> f0=1, f1=10 ; k=1 -> f0=0, f1=1
    conv.W = np.array([[[1.0, 10.0]], [[0.0, 1.0]]], dtype=np.float32)
    conv.b = np.array([0.0, 1.0], dtype=np.float32)
    Y = conv.forward(X)
    # out[t,f] = X[t]*W[0,0,f] + X[t+1]*W[1,0,f] + b[f]
    # t=0: f0=0*1+1*0=0, f1=0*10+1*1+1=2
    # t=1: f0=1,      f1=1*10+2*1+1=13
    # t=2: f0=2,      f1=2*10+3*1+1=24
    expected = np.array([[[0.0, 2.0], [1.0, 13.0], [2.0, 24.0]]], dtype=np.float32)
    np.testing.assert_allclose(Y, expected, rtol=1e-6)


def test_conv1d_stride():
    conv = Conv1D(in_channels=1, out_channels=2, kernel_size=2, stride=2, seed=0)
    X = np.random.default_rng(1).normal(size=(1, 8, 1)).astype(np.float32)
    assert conv.forward(X).shape == (1, 4, 2)  # (8-2)//2+1 = 4


def test_conv1d_backward_finite_differences():
    rng = np.random.default_rng(0)
    conv = Conv1D(in_channels=2, out_channels=3, kernel_size=3, stride=1, seed=0)
    X = rng.normal(size=(2, 7, 2)).astype(np.float64)
    dY = rng.normal(size=(2, 5, 3)).astype(np.float64)
    conv.backend = NumpyBackend(float_dtype=np.float64)
    conv.W = conv.W.astype(np.float64)
    conv.b = conv.b.astype(np.float64)
    conv.forward(X)
    dX = conv.backward(dY)

    eps = 1e-6
    # dW check
    num_dW = np.zeros_like(conv.W)
    for idx in np.ndindex(conv.W.shape):
        old = conv.W[idx]
        conv.W[idx] = old + eps
        lp = conv.forward(X)
        conv.W[idx] = old - eps
        lm = conv.forward(X)
        conv.W[idx] = old
        num_dW[idx] = np.sum((lp - lm) * dY) / (2 * eps)
    np.testing.assert_allclose(conv.dW, num_dW, rtol=1e-4, atol=1e-6)

    # dX check (all elements — tiny tensor)
    num_dX = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        old = X[idx]
        X[idx] = old + eps
        lp = conv.forward(X)
        X[idx] = old - eps
        lm = conv.forward(X)
        X[idx] = old
        num_dX[idx] = np.sum((lp - lm) * dY) / (2 * eps)
    np.testing.assert_allclose(dX, num_dX, rtol=1e-4, atol=1e-6)


def test_conv1d_apply_gradients():
    from src.nn.optim import SGD
    conv = _conv()
    X = np.random.default_rng(0).normal(size=(2, 6, 3)).astype(np.float32)
    conv.forward(X)
    conv.backward(np.ones((2, 4, 5), dtype=np.float32))
    W0 = conv.W.copy()
    conv.apply_gradients(SGD(lr=0.1))
    assert not np.allclose(conv.W, W0)


def test_maxpool1d_values_and_shape():
    pool = MaxPool1D(pool_size=2)
    X = np.array([[[1.0, 5.0], [3.0, 2.0], [0.0, 7.0], [4.0, 1.0]]], dtype=np.float32)
    Y = pool.forward(X)
    assert Y.shape == (1, 2, 2)
    np.testing.assert_allclose(Y, [[[3.0, 5.0], [4.0, 7.0]]])


def test_maxpool1d_stride():
    pool = MaxPool1D(pool_size=2, stride=1)
    X = np.arange(12, dtype=np.float32).reshape(1, 6, 2)
    Y = pool.forward(X)
    assert Y.shape == (1, 5, 2)  # (6-2)//1+1


def test_maxpool1d_backward_routes_to_argmax():
    pool = MaxPool1D(pool_size=2)
    X = np.array([[[1.0], [4.0], [2.0], [3.0]]], dtype=np.float32)
    pool.forward(X)
    dY = np.array([[[1.0], [1.0]]], dtype=np.float32)
    dX = pool.backward(dY)
    # windows [1,4]→argmax idx1, [2,3]→argmax idx3
    np.testing.assert_allclose(dX.reshape(-1), [0.0, 1.0, 0.0, 1.0])


def test_maxpool1d_backward_finite_differences():
    rng = np.random.default_rng(0)
    pool = MaxPool1D(pool_size=3, stride=2)
    X = rng.normal(size=(2, 9, 2)).astype(np.float64)
    dY = rng.normal(size=(2, 4, 2)).astype(np.float64)
    pool.backend = NumpyBackend(float_dtype=np.float64)
    X64 = X.astype(np.float64)
    pool.forward(X64)
    dX = pool.backward(dY)
    eps = 1e-6
    for idx in [(0, 0, 0), (0, 4, 1), (1, 8, 0), (1, 2, 1)]:
        old = X64[idx]
        X64[idx] = old + eps
        lp = pool.forward(X64)
        X64[idx] = old - eps
        lm = pool.forward(X64)
        X64[idx] = old
        num = np.sum((lp - lm) * dY) / (2 * eps)
        assert abs(num - dX[idx]) < 1e-5, (idx, num, dX[idx])


def test_flatten_roundtrip():
    flat = Flatten()
    X = np.random.default_rng(0).normal(size=(2, 5, 4)).astype(np.float32)
    Y = flat.forward(X)
    assert Y.shape == (2, 20)
    dX = flat.backward(np.ones((2, 20), dtype=np.float32))
    assert dX.shape == X.shape
    np.testing.assert_allclose(dX, np.ones_like(X))


def test_expand_dims():
    exp = ExpandDims(axis=-1)
    X = np.random.default_rng(0).normal(size=(3, 7)).astype(np.float32)
    Y = exp.forward(X)
    assert Y.shape == (3, 7, 1)
    dX = exp.backward(np.ones((3, 7, 1), dtype=np.float32))
    assert dX.shape == (3, 7)
    np.testing.assert_allclose(dX, np.ones_like(X))
