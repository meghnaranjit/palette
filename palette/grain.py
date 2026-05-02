"""
Granular synthesis from a magnitude spectrum.

Given a log-magnitude spectrum (from NMF reconstruction or direct corpus lookup),
synthesize a grain via IFFT with randomised phase, then overlap-add a stream
of such grains to produce a sustained texture.
"""

from __future__ import annotations
import numpy as np


def spectrum_to_grain(
    log_spectrum: np.ndarray,
    fft_size: int,
    window: np.ndarray | None = None,
) -> np.ndarray:
    """
    Synthesize a single grain from a log-magnitude spectrum.

    Parameters
    ----------
    log_spectrum : np.ndarray, shape (fft_size // 2 + 1,)
    fft_size : int
    window : optional Hann window of length fft_size

    Returns
    -------
    grain : np.ndarray, shape (fft_size,)
    """
    magnitude = np.expm1(np.clip(log_spectrum, 0, None))
    phase = np.random.uniform(0, 2 * np.pi, size=magnitude.shape)
    spectrum = magnitude * np.exp(1j * phase)
    grain = np.fft.irfft(spectrum, n=fft_size)

    if window is None:
        window = np.hanning(fft_size)
    return grain * window


def synthesize_texture(
    log_spectrum: np.ndarray,
    fft_size: int,
    duration_sec: float,
    sr: int = 44100,
    hop_size: int | None = None,
    scatter: float = 0.0,
) -> np.ndarray:
    """
    Produce a sustained texture by overlap-adding grains from a single spectrum.

    Parameters
    ----------
    log_spectrum : np.ndarray, shape (fft_size // 2 + 1,)
    duration_sec : float
    hop_size : int, defaults to fft_size // 2 (50% overlap)
    scatter : float
        Fraction of hop_size to randomly offset each grain start (0 = none).

    Returns
    -------
    audio : np.ndarray
    """
    if hop_size is None:
        hop_size = fft_size // 2

    n_samples = int(duration_sec * sr)
    output = np.zeros(n_samples + fft_size)
    window = np.hanning(fft_size)

    pos = 0
    while pos < n_samples:
        grain = spectrum_to_grain(log_spectrum, fft_size, window)
        offset = int(np.random.uniform(-scatter, scatter) * hop_size) if scatter > 0 else 0
        start = max(0, pos + offset)
        end = start + fft_size
        if end <= len(output):
            output[start:end] += grain
        pos += hop_size

    # normalise
    peak = np.max(np.abs(output))
    if peak > 0:
        output /= peak

    return output[:n_samples].astype(np.float32)
