"""
One Euro filter (Casiez et al., CHI 2012) for keypoint smoothing.

A plain moving average trades jitter for lag. The One Euro filter adapts its
cut-off frequency to the speed of each keypoint:
  * keypoint almost still  -> low cut-off  -> strong smoothing (no jitter on holds)
  * keypoint moving fast   -> high cut-off -> little smoothing (no lag on reps)
Vectorised: filters all 17 keypoints (x, y) at once.
"""

import math
from typing import Optional

import numpy as np


def _alpha(cutoff: np.ndarray, dt: float) -> np.ndarray:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.015, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x: Optional[np.ndarray] = None
        self._dx: Optional[np.ndarray] = None
        self._t: Optional[float] = None

    def __call__(self, x: np.ndarray, t: float, valid: Optional[np.ndarray] = None) -> np.ndarray:
        """x: (N, 2) positions, valid: (N,) bool -- invalid points restart their filter."""
        x = np.asarray(x, dtype=float)
        if self._x is None or self._t is None or t <= self._t:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = _alpha(np.full(len(x), self.d_cutoff), dt)[:, None]
        dx_hat = a_d * dx + (1 - a_d) * self._dx
        speed = np.linalg.norm(dx_hat, axis=1)
        a = _alpha(self.min_cutoff + self.beta * speed, dt)[:, None]
        x_hat = a * x + (1 - a) * self._x
        if valid is not None:
            fresh = ~np.asarray(valid, bool)
            x_hat[fresh], dx_hat[fresh] = x[fresh], 0.0
        self._x, self._dx, self._t = x_hat, dx_hat, t
        return x_hat.copy()
