"""
Real-time granular texture synthesizer.

Key design choices
------------------
- Phase-continuous synthesis: phase advances deterministically each hop.
- Hop jitter (±25%): randomises grain spacing to break the comb-filter
  periodicity that fixed-hop granular synthesis introduces.
- Soft flush on set_spectrum(): zeroes buffered audio beyond the OLA
  safety margin so cursor changes are heard in ~one grain period (~46ms).
- Wake event: synthesis thread responds to set_spectrum() immediately
  instead of sleeping through a fixed poll interval.
"""

from __future__ import annotations

import threading
import time
import numpy as np
import sounddevice as sd

_RING = 1 << 18
_MASK = _RING - 1


class GranularEngine:
    def __init__(
        self,
        fft_size: int = 12288,
        synth_fft_size: int = 2048,
        sr: int = 44100,
        grain_hop: int = 1024,
        blocksize: int = 256,
        crossfade_sec: float = 0.08,
        hop_jitter: float = 0.25,    # ±fraction of grain_hop randomised per grain
    ):
        self.fft_size = fft_size
        self.synth_fft_size = synth_fft_size
        self.sr = sr
        self.grain_hop = grain_hop
        self.blocksize = blocksize
        self.hop_jitter = hop_jitter
        self.window = np.hanning(synth_fft_size).astype(np.float32)

        n_bins = synth_fft_size // 2 + 1
        self._x_in = np.linspace(0.0, 1.0, fft_size // 2 + 1)
        self._x_out = np.linspace(0.0, 1.0, n_bins)
        self._phase = np.zeros(n_bins, dtype=np.float64)
        self._phase_advance = 2.0 * np.pi * np.arange(n_bins) * grain_hop / synth_fft_size

        self._buf = np.zeros(_RING, dtype=np.float32)
        self._read = 0
        self._write = synth_fft_size * 2

        self._lock = threading.Lock()
        self._wake = threading.Event()

        self._spec_lock = threading.Lock()
        self._cur_spec: np.ndarray | None = None
        self._tgt_spec: np.ndarray | None = None
        self._alpha = 1.0
        self._alpha_step = 1.0 / max(1, crossfade_sec * sr / grain_hop)

        self._running = False
        self._thread: threading.Thread | None = None
        self._stream: sd.OutputStream | None = None

    # ------------------------------------------------------------------ public

    def set_spectrum(self, log_spec: np.ndarray) -> None:
        with self._spec_lock:
            if self._cur_spec is None:
                self._cur_spec = log_spec.astype(np.float32)
            else:
                self._tgt_spec = log_spec.astype(np.float32)
                self._alpha = 0.0
        self._soft_flush()
        self._wake.set()

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._synthesis_loop, daemon=True, name="granular-synth"
        )
        self._thread.start()
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            channels=1,
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        self._running = False
        self._wake.set()
        if self._stream:
            self._stream.stop()
            self._stream.close()

    # ----------------------------------------------------------------- private

    def _soft_flush(self) -> None:
        """Zero pending audio beyond one grain's safety margin.
        New grains will be heard within synth_fft_size/sr ≈ 46ms."""
        safety = self.synth_fft_size
        with self._lock:
            new_write = (self._read + safety) & _MASK
            w = self._write
            r = new_write
            if r == w:
                return
            if r < w:
                self._buf[r:w] = 0.0
            else:
                self._buf[r:] = 0.0
                self._buf[:w] = 0.0
            self._write = new_write

    def _get_blended_spec(self) -> np.ndarray | None:
        with self._spec_lock:
            if self._cur_spec is None:
                return None
            if self._tgt_spec is None:
                return self._cur_spec
            spec = (1.0 - self._alpha) * self._cur_spec + self._alpha * self._tgt_spec
            self._alpha = min(1.0, self._alpha + self._alpha_step)
            if self._alpha >= 1.0:
                self._cur_spec = self._tgt_spec
                self._tgt_spec = None
            return spec.astype(np.float32)

    def _resample_spec(self, log_spec: np.ndarray) -> np.ndarray:
        if len(log_spec) == len(self._x_out):
            return log_spec
        return np.interp(self._x_out, self._x_in, log_spec).astype(np.float32)

    def _synth_grain(self, log_spec: np.ndarray) -> np.ndarray:
        spec_s = self._resample_spec(log_spec)
        mag = np.expm1(np.clip(spec_s, 0.0, None)).astype(np.float64)
        jitter = np.random.normal(0.0, 0.15, len(self._phase))
        spectrum = mag * np.exp(1j * (self._phase + jitter))
        grain = np.fft.irfft(spectrum, n=self.synth_fft_size)
        self._phase += self._phase_advance
        self._phase %= 2.0 * np.pi
        return (grain * self.window).astype(np.float32)

    def _ola_write(self, grain: np.ndarray) -> None:
        w = self._write
        end = w + self.synth_fft_size
        # Randomise hop to break comb-filter periodicity
        jitter = int(self.grain_hop * np.random.uniform(-self.hop_jitter, self.hop_jitter))
        hop = max(64, self.grain_hop + jitter)
        with self._lock:
            if end <= _RING:
                self._buf[w:end] += grain
            else:
                split = _RING - w
                self._buf[w:] += grain[:split]
                self._buf[:end - _RING] += grain[split:]
            self._write = (w + hop) & _MASK

    def _ahead(self) -> int:
        return (self._write - self._read) & _MASK

    def _synthesis_loop(self) -> None:
        target = self.synth_fft_size * 3   # ~139ms — low enough to feel responsive
        while self._running:
            self._wake.wait(timeout=0.02)
            self._wake.clear()
            while self._ahead() < target:
                spec = self._get_blended_spec()
                if spec is not None:
                    self._ola_write(self._synth_grain(spec))
                else:
                    time.sleep(0.005)
                    break

    def _audio_callback(
        self, outdata: np.ndarray, frames: int, time_info, status
    ) -> None:
        r = self._read
        end = r + frames
        with self._lock:
            if end <= _RING:
                outdata[:, 0] = self._buf[r:end]
                self._buf[r:end] = 0.0
            else:
                split = _RING - r
                outdata[:split, 0] = self._buf[r:]
                outdata[split:, 0] = self._buf[:end - _RING]
                self._buf[r:] = 0.0
                self._buf[:end - _RING] = 0.0
        self._read = end & _MASK
