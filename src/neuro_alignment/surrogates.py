"""IAAFT (Iterative Amplitude Adjusted Fourier Transform) surrogate generator.

Generates null-control trajectories preserving BOTH the exact marginal amplitude
distribution AND the power spectrum (1/f profile) of each latent channel while
destroying phase-locked dynamical coupling (Schreiber & Schmitz, PRL 1996).
"""

from __future__ import annotations

import numpy as np


def iaaft_surrogate_1d(x: np.ndarray, rng: np.random.Generator, n_iter: int = 25) -> np.ndarray:
    """Compute a single 1D IAAFT surrogate matching amplitude distribution and FFT magnitude."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.shape[0]
    if n < 4 or np.std(x) < 1e-12:
        return x.copy()

    x_sorted = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))

    # Start from a random permutation of the original values
    y = rng.permutation(x)
    for _ in range(n_iter):
        fy = np.fft.rfft(y)
        phase = np.angle(fy)
        y_spec = np.fft.irfft(target_amp * np.exp(1j * phase), n=n)
        rank = np.argsort(np.argsort(y_spec))
        y_new = x_sorted[rank]
        if np.allclose(y_new, y, rtol=1e-6, atol=1e-8):
            y = y_new
            break
        y = y_new
    return y


def iaaft_surrogate_matrix(X: np.ndarray, seed: int = 0, n_iter: int = 25) -> np.ndarray:
    """Apply IAAFT independently per column of [T, D] latent trajectory matrix."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D matrix [T, D], got shape {X.shape}")
    rng = np.random.default_rng(seed)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        out[:, j] = iaaft_surrogate_1d(X[:, j], rng=rng, n_iter=n_iter)
    return out
