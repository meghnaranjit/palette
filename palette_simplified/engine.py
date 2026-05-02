"""
Two engines:

GranularEngine  — chunk-jump synthesis: plays a random-length consecutive run
                  of audio, then jumps to a timbrally similar position (KDTree),
                  with crossfade (trapezoid OLA) at every boundary.
LinearEngine    — straightforward linear playback with seek support.
"""

from __future__ import annotations

import time
import threading
import numpy as np
import sounddevice as sd
import librosa
from scipy.spatial import KDTree
from scipy.signal import butter as _butter, sosfilt as _sosfilt

_RING        = 1 << 21
_MASK        = _RING - 1
_FEAT_BINS   = 32
_K_NEIGHBORS = 2


# ──────────────────────────────────────────────── segment analysis bundle ──

class _SegBundle:
    __slots__ = ("seg", "positions", "features", "kdtree", "cur_feat",
                 "is_rhythmic", "beat_samples", "is_onset_based")

    def __init__(self, seg, positions, features, kdtree,
                 is_rhythmic: bool = False, beat_samples: int = 0,
                 is_onset_based: bool = False):
        self.seg            = seg
        self.positions      = positions
        self.features       = features
        self.kdtree         = kdtree
        self.cur_feat: np.ndarray | None = None
        self.is_rhythmic    = is_rhythmic
        self.beat_samples   = beat_samples
        self.is_onset_based = is_onset_based


# ═══════════════════════════════════════════════════════════ GranularEngine

class GranularEngine:
    def __init__(
        self,
        sr: int         = 44100,
        grain_size: int = 4096,     # base analysis window; also xfade = grain_size // 2
        hop: int        = 1024,     # analysis stride (feature grid)
        blocksize: int  = 256,
    ):
        self.sr         = sr
        self.grain_size = grain_size
        self.hop        = hop
        self.blocksize  = blocksize
        self.xfade           = grain_size * 2
        self.chunk_target_sec = 6.0                # fallback duration (seconds) for "Xs" mode
        self._chunk_mode      = "auto"             # see set_chunk_mode()

        # Feature interpolation grids
        self._x_in  = np.linspace(0.0, 1.0, self.grain_size // 2 + 1)
        self._x_out = np.linspace(0.0, 1.0, _FEAT_BINS)

        # Ring buffer
        self._buf       = np.zeros(_RING, dtype=np.float32)
        self._read      = 0
        self._write     = self.grain_size * 2
        self._buf_lock  = threading.Lock()

        self._bundle: _SegBundle | None = None
        self._bundle_lock = threading.Lock()

        self._wake    = threading.Event()
        self._muted   = False
        self._running = False
        self._thread: threading.Thread | None = None
        self._stream: sd.OutputStream | None  = None
        self._chunk_pos:       int   = 0    # last synthesis start position (for viz)
        self._chunk_wall_time: float = 0.0  # wall time when chunk was placed
        self._chunk_dur_samp:  int   = 0    # sample length of that chunk

    def set_chunk_target(self, seconds: float) -> None:
        self.chunk_target_sec = seconds

    def set_chunk_mode(self, mode: str) -> None:
        """
        Set the chunk-length strategy.

        Musical modes (beat-aware):
          "auto"   — infer: 2 bars if rhythmic, tight (~1.5 s) if onset-heavy, else target_sec
          "1b"     — 1 beat
          "2b"     — 2 beats
          "1bar"   — 1 bar  (4 beats, 4/4 assumed)
          "2bar"   — 2 bars
          "4bar"   — 4 bars
        Non-rhythmic material falls back to an equivalent number of seconds at 120 BPM.

        Fixed-duration modes (with ±15% jitter):
          "4s", "8s", … — target in seconds
        """
        self._chunk_mode = mode
        if mode.endswith("s") and mode[:-1].replace(".", "", 1).isdigit():
            self.chunk_target_sec = float(mode[:-1])

    # ──────────────────────────────────────────────────────────── public ──

    @property
    def chunk_pos(self) -> int:
        """Last synthesis start position within the current segment (for visualisation)."""
        return self._chunk_pos

    @property
    def chunk_wall_time(self) -> float:
        """Wall time (monotonic) when the last chunk was placed into the ring buffer."""
        return self._chunk_wall_time

    @property
    def chunk_dur_samp(self) -> int:
        """Sample length of the last synthesised chunk."""
        return self._chunk_dur_samp

    def mute(self) -> None:
        self._muted = True
        self._soft_flush()

    def unmute(self) -> None:
        self._muted = False
        self._wake.set()

    def set_segment(self, audio: np.ndarray) -> None:
        bundle = self._analyse(audio)
        self._muted = True          # stop synthesis before touching the buffer
        with self._bundle_lock:
            self._bundle = bundle
        self._soft_flush()          # clear stale lookahead; leaves _muted=True
        # Caller must call unmute() to resume — this ensures no synthesis happens
        # between the flush and the caller's unmute, eliminating the write race.

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="granular-synth"
        )
        self._thread.start()
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            channels=1,
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        self._running = False
        self._wake.set()
        if self._stream:
            self._stream.stop()
            self._stream.close()

    # ───────────────────────────────────────────────────────── analysis ──

    def _analyse(self, audio: np.ndarray) -> _SegBundle:
        seg  = audio.astype(np.float32)
        peak = np.abs(seg).max()
        if peak > 1e-6:
            seg = seg / peak * 0.4

        # Tile short segments so wrapping stays within real audio (no silence clicks)
        min_len  = self.grain_size * 2
        orig_len = len(seg)
        if orig_len < min_len:
            repeats = (min_len + orig_len - 1) // orig_len
            seg = np.tile(seg, repeats)[:min_len]
            # Smooth each tile joint with a V-dip to eliminate join clicks
            jf = min(64, orig_len // 4)
            if jf > 1:
                fade = np.linspace(1.0, 0.0, jf, dtype=np.float32)
                for j in range(1, repeats):
                    joint = j * orig_len
                    if joint - jf >= 0 and joint + jf <= len(seg):
                        seg[joint - jf : joint] *= fade
                        seg[joint : joint + jf] *= fade[::-1]

        # ── Beat detection ──────────────────────────────────────────────
        onset_env   = librosa.onset.onset_strength(y=seg, sr=self.sr,
                                                   hop_length=self.hop)
        _, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env,
                                                  sr=self.sr,
                                                  hop_length=self.hop)
        is_rhythmic  = False
        beat_samples = 0
        beat_positions: np.ndarray | None = None

        if len(beat_frames) >= 4:
            ibi = np.diff(beat_frames)                        # inter-beat intervals (frames)
            cov = ibi.std() / (ibi.mean() + 1e-8)            # coefficient of variation
            if cov < 0.15:
                is_rhythmic  = True
                beat_samples = int(np.median(ibi) * self.hop)
                beat_positions = (beat_frames * self.hop).astype(np.int32)
                # Keep only positions with enough room for feature window
                beat_positions = beat_positions[
                    beat_positions < len(seg) - self.grain_size
                ]
                if len(beat_positions) == 0:
                    is_rhythmic = False

        # ── Feature extraction ──────────────────────────────────────────
        # Priority: rhythmic → beat positions; transient-rich → onset positions; else → stride
        is_onset_based = False
        if is_rhythmic and beat_positions is not None:
            positions = beat_positions
        else:
            # Snap to onsets for transient-heavy material
            onset_frames  = librosa.onset.onset_detect(
                onset_envelope=onset_env, sr=self.sr, hop_length=self.hop)
            onset_samples = (onset_frames * self.hop).astype(np.int32)
            onset_samples = onset_samples[onset_samples < len(seg) - self.grain_size]
            if len(onset_samples) >= 4:
                positions      = onset_samples
                is_onset_based = True
            else:
                positions = np.arange(0, len(seg) - self.grain_size,
                                      self.hop, dtype=np.int32)
                if len(positions) == 0:
                    positions = np.array([0], dtype=np.int32)

        features = np.zeros((len(positions), _FEAT_BINS), dtype=np.float32)
        win = np.hanning(self.grain_size).astype(np.float32)
        for i, pos in enumerate(positions):
            grain   = seg[pos: pos + self.grain_size] * win
            log_mag = np.log1p(np.abs(np.fft.rfft(grain)))
            features[i] = np.interp(self._x_out, self._x_in, log_mag)

        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features /= np.where(norms > 1e-8, norms, 1.0)

        return _SegBundle(seg, positions, features, KDTree(features),
                          is_rhythmic=is_rhythmic, beat_samples=beat_samples,
                          is_onset_based=is_onset_based)

    # ──────────────────────────────────────────────────────── synthesis ──

    def _synth_chunk(self, bundle: _SegBundle) -> np.ndarray | None:
        """
        Jump to a timbrally similar position (KDTree), extract a random-length
        consecutive run, apply trapezoid window for crossfade at boundaries.
        """
        if len(bundle.positions) == 0:
            return None

        # KDTree jump: pick from k most similar positions to previous chunk
        if bundle.cur_feat is None:
            idx = np.random.randint(len(bundle.positions))
        else:
            k = min(_K_NEIGHBORS, len(bundle.positions))
            _, idxs = bundle.kdtree.query(bundle.cur_feat, k=k)
            idx = int(idxs[np.random.randint(k)])

        pos = int(bundle.positions[idx])
        seg = bundle.seg
        self._chunk_pos       = pos            # expose for visualisation
        self._chunk_wall_time = time.monotonic()  # when this chunk was synthesised

        # ── Chunk length ────────────────────────────────────────────────────
        # beat_samp: samples per beat (real if rhythmic, else ~120 BPM fallback)
        beat_ok   = bundle.is_rhythmic and bundle.beat_samples > 0
        beat_samp = bundle.beat_samples if beat_ok else int(0.5 * self.sr)
        mode      = self._chunk_mode

        if mode == "auto":
            if beat_ok:
                chunk_len = 8 * bundle.beat_samples          # 2 bars in 4/4
            elif bundle.is_onset_based:
                chunk_len = int(1.5 * self.sr)               # tight: transient material
            else:
                chunk_len = int(self.chunk_target_sec * self.sr)   # sustained: use target
        elif len(mode) >= 2 and mode[-1] == "b" and mode[:-1].isdigit():   # "1b", "2b"
            chunk_len = int(mode[:-1]) * beat_samp
        elif mode.endswith("bar") and mode[:-3].isdigit():                  # "1bar"…"4bar"
            chunk_len = int(mode[:-3]) * 4 * beat_samp
        elif mode.endswith("s") and mode[:-1].replace(".", "", 1).isdigit():
            secs      = float(mode[:-1])
            jitter    = int(secs * self.sr * 0.15)
            chunk_len = int(secs * self.sr) + np.random.randint(-jitter, jitter + 1)
        else:
            chunk_len = int(self.chunk_target_sec * self.sr)

        # Safety: cap to half the ring buffer and at most the segment length
        max_chunk = _RING >> 1
        chunk_len = max(self.grain_size, min(chunk_len, len(seg), max_chunk))
        self._chunk_dur_samp = chunk_len   # expose for smooth viz interpolation

        # Extract chunk; at most one loop wrap since chunk_len <= len(seg)
        indices = (pos + np.arange(chunk_len)) % len(seg)
        chunk   = seg[indices]

        # Smooth the single possible wrap boundary with a cosine fade (512 samples ≈ 12 ms).
        # Only applied when the chunk actually crosses the segment boundary.
        wrap_at = len(seg) - pos
        if 0 < wrap_at < chunk_len:
            mf   = min(512, wrap_at, chunk_len - wrap_at)
            if mf > 1:
                t    = np.linspace(0.0, np.pi / 2, mf, dtype=np.float32)
                fade = np.cos(t).astype(np.float32)           # 1 → 0, smooth
                chunk[wrap_at - mf : wrap_at] *= fade
                chunk[wrap_at : wrap_at + mf] *= fade[::-1]   # 0 → 1

        # Randomly reverse ~30 % of chunks for textural variety (swells, reverse attacks).
        # Skip for onset-based material — reversing turns attacks into smeared swells.
        if not bundle.is_onset_based and np.random.random() < 0.3:
            chunk = chunk[::-1].copy()

        # Trapezoid window: linear fade-in/out over xfade samples, flat middle.
        # Onset-based chunks use a short 512-sample (~12 ms) xfade so transient
        # punch is preserved AND the OLA partition-of-unity still holds
        # (fade_out_prev[k] + fade_in_curr[k] = 1 for all k in the overlap).
        xf  = self.xfade
        win = np.ones(chunk_len, dtype=np.float32)
        if chunk_len > 2 * xf:
            win[:xf]  = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            win[-xf:] = np.linspace(1.0, 0.0, xf, dtype=np.float32)
        else:
            xf  = chunk_len // 2
            win = np.hanning(chunk_len).astype(np.float32)

        hop = max(128, chunk_len - xf)

        # Store feature at END of chunk so next jump matches incoming start to outgoing end
        end_pos   = min(pos + chunk_len - self.grain_size, len(seg) - self.grain_size)
        end_pos   = max(0, end_pos)
        end_grain = seg[end_pos: end_pos + self.grain_size] * np.hanning(self.grain_size).astype(np.float32)
        log_mag   = np.log1p(np.abs(np.fft.rfft(end_grain)))
        end_feat  = np.interp(self._x_out, self._x_in, log_mag).astype(np.float32)
        end_feat /= (np.linalg.norm(end_feat) + 1e-8)
        bundle.cur_feat = end_feat

        return chunk * win, hop

    def _ola_write(self, chunk: np.ndarray, hop: int) -> None:
        """OLA with hop = chunk_len - xfade so crossfades overlap perfectly."""
        if self._muted:
            return   # fast path: skip stale in-flight chunks after mute/flush
        chunk_len = len(chunk)
        with self._buf_lock:
            if self._muted:
                return   # re-check inside lock: _soft_flush may have run first
            w   = self._write        # read inside lock — avoids race with _soft_flush
            end = w + chunk_len
            if end <= _RING:
                self._buf[w:end] += chunk
            else:
                split = _RING - w
                self._buf[w:] += chunk[:split]
                self._buf[: end - _RING] += chunk[split:]
            self._write = (w + hop) & _MASK

    def _soft_flush(self) -> None:
        fade_len = 512   # ~12 ms fade-out before silence (prevents click on segment switch)
        safety   = self.grain_size
        with self._buf_lock:
            # Fade out the tail of the protected region so there's no hard cut to silence
            f_start = (self._read + safety - fade_len) & _MASK
            f_end   = (self._read + safety) & _MASK
            fade    = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
            if f_start < f_end:
                self._buf[f_start:f_end] *= fade
            else:
                split = _RING - f_start
                self._buf[f_start:] *= fade[:split]
                self._buf[:f_end]   *= fade[split:]
            new_write = f_end
            r = self._read
            w = self._write
            # Use modular distance to determine how far ahead _write is from _read.
            # Raw integer comparison is wrong when positions wrap around the ring.
            ahead_at_flush = (w - r) & _MASK
            safety = self.grain_size
            if ahead_at_flush >= safety:
                # synthesis ran ahead past the protected boundary; clear everything
                # from new_write up to w (lookahead) plus one xfade of OLA tail.
                clear_len = (ahead_at_flush - safety) + self.xfade
            else:
                # synthesis barely kept up; just clear the OLA tail so += is clean.
                clear_len = self.xfade
            if clear_len > 0:
                clear_end = new_write + clear_len
                if clear_end <= _RING:
                    self._buf[new_write:clear_end] = 0.0
                else:
                    self._buf[new_write:] = 0.0
                    self._buf[:clear_end - _RING] = 0.0
            self._write = new_write

    def _ahead(self) -> int:
        return (self._write - self._read) & _MASK

    def _loop(self) -> None:
        target = self.grain_size * 6   # ~558ms lookahead
        while self._running:
            self._wake.wait(timeout=0.02)
            self._wake.clear()
            if self._muted:
                continue
            while self._ahead() < target and not self._muted:
                with self._bundle_lock:
                    bundle = self._bundle
                if bundle is not None:
                    result = self._synth_chunk(bundle)
                    if result is not None:
                        chunk, hop = result
                        self._ola_write(chunk, hop)
                    else:
                        break   # no positions in bundle; avoid spin
                else:
                    time.sleep(0.005)
                    break

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        r   = self._read
        end = r + frames
        with self._buf_lock:
            if end <= _RING:
                outdata[:, 0] = self._buf[r:end]
                self._buf[r:end] = 0.0
            else:
                split = _RING - r
                outdata[:split, 0] = self._buf[r:]
                outdata[split:, 0] = self._buf[: end - _RING]
                self._buf[r:] = 0.0
                self._buf[: end - _RING] = 0.0
            self._read = end & _MASK   # inside lock so _soft_flush always sees current _read


# ═══════════════════════════════════════════════════════════ LinearEngine

class LinearEngine:
    """Simple linear playback with seek."""

    def __init__(self, audio: np.ndarray, sr: int, blocksize: int = 1024):
        self._audio    = audio.astype(np.float32)
        self.sr        = sr
        self.blocksize = blocksize
        self._pos      = 0
        self._playing  = False
        self._lock     = threading.Lock()
        self._stream: sd.OutputStream | None = None

    def play(self, start_sample: int = 0) -> None:
        with self._lock:
            self._pos     = max(0, min(start_sample, len(self._audio) - 1))
            self._playing = True
        if self._stream is None:
            self._stream = sd.OutputStream(
                samplerate=self.sr,
                channels=1,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._callback,
            )
            self._stream.start()

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def resume(self) -> None:
        with self._lock:
            self._playing = True

    def seek(self, sample: int) -> None:
        with self._lock:
            self._pos = max(0, min(sample, len(self._audio) - 1))

    def stop(self) -> None:
        with self._lock:
            self._playing = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    @property
    def position(self) -> int:
        return self._pos

    @property
    def is_playing(self) -> bool:
        return self._playing

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        with self._lock:
            if not self._playing:
                outdata[:] = 0.0
                return
            pos, n = self._pos, len(self._audio)
            end = pos + frames
            if end <= n:
                outdata[:, 0] = self._audio[pos:end]
                self._pos = end
            elif pos < n:
                remaining = n - pos
                outdata[:remaining, 0] = self._audio[pos:]
                outdata[remaining:, 0]  = 0.0
                self._pos     = n
                self._playing = False
            else:
                outdata[:] = 0.0
                self._playing = False


# ════════════════════════════════════════════════════════════ MelodyEngine

_F0_HZ = 130.813   # C3 — fundamental for square/sawtooth harmonic series


class MelodyEngine:
    """
    Spectral synthesis (noise / square / sawtooth modes).

    set_segment() computes one large loop buffer using the DAFx-18 method:
    magnitude spectrum + randomised phase → seamless timbral loop with no pitch.

      noise    — exact segment magnitude spectrum (original wind behaviour)
      square   — harmonic series at C1, odd harmonics only (1/k amplitude)
      sawtooth — harmonic series at C1, all harmonics (1/k amplitude)

    Swapping segments is seamless: same loop length every time, playback
    position carries over for a smooth timbral crossfade.
    """

    _LOOP_SEC = 8.0   # loop duration; 8 s ≈ 352 k samples, FFT ~12 ms

    def __init__(self, sr: int = 44100, blocksize: int = 256):
        self.sr        = sr
        self.blocksize = blocksize
        self._loop_len = int(self._LOOP_SEC * sr)
        self._loop_buf: np.ndarray | None = None
        self._loop_pos = 0
        self._lock     = threading.Lock()
        self._muted    = True
        self._wave_type = "noise"   # "noise" | "square" | "sawtooth"
        self._stream: sd.OutputStream | None = None
        self._gen      = 0   # generation counter; incremented on each set_segment call
        self._fade_in_pos = 0
        self._fade_in_len = 2048  # ~46 ms fade-in at 44100 Hz

    # ──────────────────────────────────────────────────────────── public ──

    def set_wave_type(self, wave_type: str) -> None:
        """Set synthesis mode: 'noise', 'square', or 'sawtooth'."""
        self._wave_type = wave_type

    def set_segment(self, audio: np.ndarray, callback=None) -> None:
        """
        Build a loop buffer from the segment's spectral content (background thread).

        noise      — segment magnitude spectrum + random phase (DAFx-18 §4)
        square     — harmonic comb at C3, odd harmonics, segment's own FFT bins
        sawtooth   — harmonic comb at C3, all harmonics, segment's own FFT bins
        palindrome — segment magnitude spectrum, phase zeroed → symmetric signal

        callback is called (from the worker thread) once the buffer is ready and
        written. Pass melody.unmute so playback begins only when audio is ready.
        Stale computations (superseded by a newer set_segment call) are discarded
        without touching the buffer or calling callback.
        """
        wave_type = self._wave_type   # snapshot before spawning thread
        self._gen += 1
        gen    = self._gen
        N      = self._loop_len
        n_bins = N // 2 + 1

        seg  = audio.astype(np.float32)
        peak = np.abs(seg).max()
        if peak > 1e-6:
            seg = seg / peak
        seg_w = seg * np.hanning(len(seg)).astype(np.float32)

        def _worker() -> None:
            if wave_type in ("skeleton", "skeleton_thin", "skeleton_wide"):
                # Spectro-temporal modulation resynthesis: AM sinusoid bank.
                # Window size controls the time/frequency trade-off:
                #   thin  (256)   — high time resolution, blurry bins → fast texture
                #   mid   (2048)  — balanced
                #   wide  (12288) — high freq resolution, slow temporal → harmonic clarity
                n_fft = {"skeleton_thin": 256, "skeleton_wide": 12288}.get(wave_type, 2048)
                hop_s = n_fft // 4
                S = np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=hop_s))  # (K, T)
                T = S.shape[1]

                # Crossfade tail into head so tiled loops are seamless
                xf = min(T // 4, 32)
                if xf > 1:
                    fade_w = np.linspace(0.0, 1.0, xf)
                    S[:, -xf:] = S[:, -xf:] * (1.0 - fade_w) + S[:, :xf] * fade_w

                # Tile to fill 8-second loop
                T_need = N // hop_s + 8
                reps   = T_need // T + 2
                S_loop = np.tile(S, reps)[:, :T_need]

                # Peak locking (Laroche & Dolson 1999): find spectral peaks in the
                # mean magnitude; non-peak bins inherit their nearest peak's carrier
                # frequency. Keeps partial "families" advancing at one rate →
                # eliminates inter-bin beating / metallic phasiness.
                K        = S_loop.shape[0]
                mean_mag = S_loop.mean(axis=1)
                is_peak  = np.zeros(K, dtype=bool)
                is_peak[1:-1] = (mean_mag[1:-1] >= mean_mag[:-2]) & \
                                (mean_mag[1:-1] >= mean_mag[2:])
                is_peak[0] = is_peak[-1] = True
                peak_idx = np.where(is_peak)[0]                       # (P,)

                # Map every bin to its nearest peak bin index
                nearest = peak_idx[
                    np.argmin(np.abs(peak_idx[:, None] -
                                     np.arange(K)[None, :]), axis=0)  # (K,)
                ]

                # Random initial phase per peak; non-peaks inherit from their peak
                peak_phases = np.random.uniform(-np.pi, np.pi, len(peak_idx))
                phase_map   = dict(zip(peak_idx.tolist(), peak_phases.tolist()))
                phase_init  = np.array([phase_map[nearest[k]] for k in range(K)])  # (K,)

                # Phase-consistent advance: each bin advances at its owning peak's
                # frequency — all bins in a partial family stay perfectly in phase.
                m_arr     = np.arange(T_need, dtype=np.float64)
                advance   = (2 * np.pi * hop_s / n_fft) * nearest.astype(np.float64)
                phases_2d = phase_init[:, None] + advance[:, None] * m_arr[None, :]
                X         = S_loop * np.exp(1j * phases_2d)

                buf = librosa.istft(X, hop_length=hop_s, length=N).astype(np.float32)

            elif wave_type == "palindrome":
                # Zero-phase conversion — Välimäki et al., DAFx25.
                # Raw segment (no Hann window): spectral character must be preserved.
                # P=2 zero-padding: halves time-aliasing, doubles loop duration.
                N_seg    = len(seg) if len(seg) % 2 == 0 else len(seg) - 1
                L        = 2 * N_seg
                spec_mag = np.abs(np.fft.rfft(seg[:N_seg], n=L))

                # Minimal dephasing: inversely proportional to segment length.
                # Short segments (0.1 s) get ~0.3 rad; long (3 s+) get ~0.01 rad.
                # Adds subtle temporal spread without collapsing into noise.
                duration_s = N_seg / self.sr
                epsilon    = 0.3 * np.exp(-duration_s)
                phases     = np.random.uniform(-epsilon, epsilon,
                                               len(spec_mag)).astype(np.float64)
                spec_c     = spec_mag * np.exp(1j * phases)

                # IFFT: near-zero phases → near-palindromic signal with bloom at t=0.
                buf = np.fft.irfft(spec_c, n=L).astype(np.float32)

                # Roll bloom to center — loop boundary falls in quiet ring-down.
                buf = np.roll(buf, L // 2)

                # Analytical gain compensation (paper eq. 6, adapted for centered
                # bloom). Tent p(n): 0 at edges, 1 at center. g=1/sqrt(p+ε) lifts
                # the quiet ring-down at the edges. ε=0.05 caps max gain at ~4.5×.
                n_arr  = np.arange(L, dtype=np.float64)
                p_n    = 1.0 - np.abs(n_arr - L // 2) / (L // 2)
                g_n    = (1.0 / np.sqrt(p_n + 0.05)).astype(np.float32)
                buf    = buf * g_n

                # Short quarter-sine fade at boundaries (paper §3.2).
                xf   = min(2048, L // 16)
                fade = np.sin(0.5 * np.pi * np.arange(xf) / xf).astype(np.float32)
                buf[:xf]  *= fade
                buf[-xf:] *= fade[::-1]

                # Sharp high-cut to reduce harmonic-summation peak at the bloom.
                # 4th-order Butterworth LP at 14 kHz → 24 dB/oct rolloff above cutoff.
                sos = _butter(4, 14000.0, btype='low', fs=self.sr, output='sos')
                buf = _sosfilt(sos, buf).astype(np.float32)

            else:
                if wave_type == "noise":
                    seg_pad = np.zeros(N, dtype=np.float32)
                    seg_pad[: min(len(seg_w), N)] = seg_w[: N]
                    Rx      = np.abs(np.fft.rfft(seg_pad))
                    n_pos   = N // 2 - 1
                    theta   = np.zeros(n_bins, dtype=np.float64)
                    theta[1: n_pos + 1] = np.random.uniform(-np.pi, np.pi, n_pos)
                    out_spec = Rx * np.exp(1j * theta)
                    buf = np.fft.irfft(out_spec, n=N).astype(np.float32)

                else:  # square / sawtooth — subtractive synthesis
                    # Zero-pad to N (8 s) so detuned-voice beat frequencies stay
                    # below ~1 Hz regardless of segment length. N and n_bins are
                    # from the outer scope (_loop_len / n_bins).
                    seg_pad   = np.zeros(N, dtype=np.float32)
                    seg_pad[: min(len(seg_w), N)] = seg_w[: N]
                    seg_fft   = np.fft.rfft(seg_pad)
                    seg_mag   = np.abs(seg_fft)
                    smooth_k  = max(3, n_bins // 150)
                    envelope  = np.convolve(seg_mag, np.ones(smooth_k) / smooth_k,
                                            mode='same')
                    # 5 detuned voices (±25 cents) — coherent phases for clean waveform shape.
                    detunes = [2**(-25/1200), 2**(-12/1200), 1.0, 2**(12/1200), 2**(25/1200)]
                    weights = [0.15, 0.20, 0.30, 0.20, 0.15]
                    step    = 2 if wave_type == "square" else 1
                    out_spec = np.zeros(n_bins, dtype=np.complex128)
                    for detune, weight in zip(detunes, weights):
                        k0 = max(1, round(_F0_HZ * detune * N / self.sr))
                        k  = 1
                        while True:
                            dst = k * k0
                            if dst >= n_bins:
                                break
                            amp = envelope[dst]
                            if wave_type == "square":
                                out_spec[dst] += weight * amp
                            else:
                                out_spec[dst] += weight * amp * ((-1) ** (k + 1))
                            k += step

                    buf = np.fft.irfft(out_spec, n=N).astype(np.float32)

            # Normalise to match GranularEngine perceived loudness (peak = 0.4).
            # Square/sawtooth are periodic waveforms with crest factor ~1–1.7×,
            # vs noise/real audio at ~3–4×.  Peak-normalising them to 0.4 makes
            # them 2–4× louder in RMS.  Use RMS normalisation instead so all modes
            # sit at the same perceptual level (~0.12 RMS).
            if wave_type in ("square", "sawtooth", "palindrome", "skeleton",
                             "skeleton_thin", "skeleton_wide"):
                rms = float(np.sqrt(np.mean(buf ** 2)))
                if rms > 1e-8:
                    buf *= 0.10 / rms
                buf = np.clip(buf, -0.4, 0.4)
            else:
                pk = np.abs(buf).max()
                if pk > 1e-8:
                    buf *= 0.4 / pk

            # Only write if this is still the latest request (not superseded).
            with self._lock:
                if gen == self._gen:
                    self._loop_buf = buf
                    self._fade_in_pos = 0   # trigger playback-level fade-in
                    if wave_type == "palindrome":
                        self._loop_pos = len(buf) // 2   # start at bloom (center after roll)
            if gen == self._gen and callback is not None:
                callback()

        threading.Thread(target=_worker, daemon=True, name="melody-synth").start()

    def mute(self) -> None:
        self._muted = True

    def unmute(self) -> None:
        self._muted = False

    def start(self) -> None:
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            channels=1,
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    # ───────────────────────────────────────────────────────── playback ──

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if self._muted:
            outdata[:] = 0.0
            return
        with self._lock:
            buf = self._loop_buf
        if buf is None:
            outdata[:] = 0.0
            return
        N   = len(buf)
        pos = self._loop_pos % N   # guard against stale pos after buffer length change
        end = pos + frames
        if end <= N:
            outdata[:, 0] = buf[pos:end]
        else:
            split = N - pos
            outdata[:split, 0] = buf[pos:]
            outdata[split:, 0] = buf[: end - N]
        self._loop_pos = end % N

        # Playback-level fade-in: ramp up the first _fade_in_len samples after
        # a new buffer is loaded — prevents thump without touching the buffer.
        fi_pos = self._fade_in_pos
        if fi_pos < self._fade_in_len:
            apply = min(frames, self._fade_in_len - fi_pos)
            fi_len = self._fade_in_len
            ramp = np.linspace(fi_pos / fi_len,
                               (fi_pos + apply) / fi_len,
                               apply, dtype=np.float32)
            outdata[:apply, 0] *= ramp
            self._fade_in_pos += apply
