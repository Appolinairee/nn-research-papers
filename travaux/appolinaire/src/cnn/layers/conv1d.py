from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.core.backend import NumpyBackend
from src.core.types import Array
from src.nn.optim import Adam, SGD


@dataclass
class Conv1D:
    """1D convolution, valid padding.

    Input:  (batch, steps, in_channels)
    Output: (batch, out_steps, out_channels)  with out_steps = (steps - kernel)//stride + 1
    Weights: W (kernel_size, in_channels, out_channels), b (out_channels,)
    """

    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    seed: int | None = None
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    W: Array = field(init=False)
    b: Array = field(init=False)
    dW: Array = field(init=False)
    db: Array = field(init=False)
    _cached_X: Array | None = field(init=False, default=None, repr=False)
    _cached_out_steps: int | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if self.kernel_size < 1 or self.stride < 1:
            raise ValueError("kernel_size and stride must be positive")
        scale = np.sqrt(2.0 / max(1, self.in_channels * self.kernel_size))
        self.W = self.backend.random_normal(
            self.seed, scale, (self.kernel_size, self.in_channels, self.out_channels)
        )
        self.b = self.backend.zeros(self.out_channels)
        self.dW = self.backend.zeros_like(self.W)
        self.db = self.backend.zeros_like(self.b)

    def forward(self, X: Array) -> Array:
        xp = self.backend.xp
        X = self.backend.asarray(X)
        if X.ndim != 3 or X.shape[2] != self.in_channels:
            raise ValueError(
                f"expected input (batch, steps, {self.in_channels}), got {X.shape}"
            )
        steps = X.shape[1]
        out_steps = (steps - self.kernel_size) // self.stride + 1
        if out_steps < 1:
            raise ValueError("kernel_size larger than input sequence")
        out = xp.zeros((X.shape[0], out_steps, self.out_channels), dtype=X.dtype)
        for k in range(self.kernel_size):
            # positions k, k+stride, ..., k+stride*(out_steps-1)
            window = X[:, k:k + self.stride * out_steps:self.stride, :]
            out = out + window @ self.W[k]
        out = out + self.b
        self._cached_X = X
        self._cached_out_steps = out_steps
        return out

    def backward(self, dY: Array) -> Array:
        if self._cached_X is None or self._cached_out_steps is None:
            raise ValueError("forward must be called before backward")
        xp = self.backend.xp
        X, out_steps = self._cached_X, self._cached_out_steps
        dY = self.backend.asarray(dY)
        dX = xp.zeros_like(X)
        self.dW = xp.zeros_like(self.W)
        self.db = xp.zeros_like(self.b)
        for k in range(self.kernel_size):
            window = X[:, k:k + self.stride * out_steps:self.stride, :]
            # dW[k][c, f] = sum_{n,t} window[n,t,c] * dY[n,t,f]
            self.dW[k] = xp.einsum("ntc,ntf->cf", window, dY)
            dX[:, k:k + self.stride * out_steps:self.stride, :] += dY @ self.W[k].T
        self.db = xp.sum(dY, axis=(0, 1))
        return dX

    def apply_gradients(
        self,
        optimizer: SGD | float | None = None,
        *,
        lr: float | None = None,
    ) -> None:
        if optimizer is None:
            if lr is None:
                raise TypeError("provide optimizer or lr")
            optimizer = lr
        elif lr is not None:
            raise TypeError("provide optimizer or lr, not both")
        if isinstance(optimizer, (Adam, SGD)):
            self.W = optimizer.step(self.W, self.dW, param_id=(id(self), "W"))
            self.b = optimizer.step(self.b, self.db, param_id=(id(self), "b"))
            return
        self.W = self.W - optimizer * self.dW
        self.b = self.b - optimizer * self.db
