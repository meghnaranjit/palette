"""
Spectral analysis: large-FFT magnitude spectra from audio files.
"""

import numpy as np
import librosa


FFT_SIZE = 12288
HOP_SIZE = 4096


def load_audio(path: str, sr: int = 44100) -> tuple[np.ndarray, int]:
    audio, sr = librosa.load(path, sr=sr, mono=True)
    return audio, sr


def extract_frames(
    audio: np.ndarray,
    sr: int,
    fft_size: int = FFT_SIZE,
    hop_size: int = HOP_SIZE,
) -> np.ndarray:
    """
    Compute log-magnitude spectra for each frame.

    Returns
    -------
    frames : np.ndarray, shape (n_frames, fft_size // 2 + 1)
        Log-magnitude spectra, one row per frame.
    """
    window = np.hanning(fft_size)
    frames = librosa.util.frame(audio, frame_length=fft_size, hop_length=hop_size)
    # frames shape: (fft_size, n_frames)
    windowed = frames * window[:, np.newaxis]
    spectra = np.abs(np.fft.rfft(windowed, n=fft_size, axis=0))  # (fft_size//2+1, n_frames)
    log_spectra = np.log1p(spectra).T  # (n_frames, fft_size//2+1)
    return log_spectra
