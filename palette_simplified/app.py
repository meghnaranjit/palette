"""
Palette Simplified — waveform visualiser with segment-based synthesis.

Modes
-----
Waveform / melody enabled  (default)
    Hover a segment to granular-synthesise it indefinitely via chunk-jump OLA
    with KDTree timbral-similarity navigation and optional beat alignment.
    Pitch, rhythm, and melodic character are preserved.
    Click a segment to lock synthesis to it; click again to unlock.

Waveform / melody disabled  (spectral / wind)
    Synthesis uses the DAFx-18 endless-sound method: segment magnitude
    spectrum with randomised phase → timbral colour and vibe without pitch.
    The star is fixed at the segment centre (no trail).
    Chunk dropdown is hidden — chunk size is irrelevant in this mode.

Waveform / original
    Linear playback of the full track. Click anywhere on the waveform to seek.
    Toggle with the "○ original" button.

Palette
    2-D scatter plot of all segments projected via PCA on mean MFCCs. Similar
    timbres cluster together; circle area is proportional to segment duration.
    Hover a circle to hear its texture; click to lock it.
    In original mode, the scatter highlights whichever segment is currently
    playing as the track progresses.

Controls
--------
Mouse hover (waveform)    : select segment → synthesis
Mouse click (waveform)    : lock segment or seek (original)
Mouse hover (palette)     : select circle → synthesis
Mouse click (palette)     : lock/unlock circle
SPACE                     : pause / resume
ESC / Q                   : quit
Palette icon button       : toggle palette scatter ↔ waveform
○ original button         : toggle original linear ↔ granular
■ stop / ▶ play button    : pause / resume
♩ melody button           : melody enabled  → granular synthesis (pitch preserved)
✦ melody button           : melody disabled → spectral noise (timbral glow, no pitch)
Penalty dropdown          : segmentation granularity (higher → fewer segments)
Chunk dropdown            : granular chunk strategy (melody enabled only)
                            auto     — beat-aware: 2 bars if rhythmic, tight if
                                       percussive, target duration otherwise
                            1b/2b    — 1 or 2 beats (falls back to ~120 BPM)
                            1–4 bar  — bar multiples in 4/4
                            4s/8s    — fixed seconds with ±15% jitter
"""

from __future__ import annotations

import math
import time
import threading
from pathlib import Path
import numpy as np
import pygame
from .segment import Segment, _PALETTE
from .engine import GranularEngine, LinearEngine, MelodyEngine

# ─────────────────────────────────────────────────────────────── layout ──

_BG            = (8, 8, 12)
_WAVE_H        = 220
_HUD_H         = 64
_DIVIDER_COL   = (52, 55, 72)
_SEPARATOR_COL = (60, 71, 96)

_PEN_OPTIONS   = [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0]
_CHUNK_KEYS    = ["auto", "1b",     "2b",      "1bar",  "2bar",   "4bar",   "4s", "8s"]
_CHUNK_DISPLAY = ["auto", "1 beat", "2 beats", "1 bar", "2 bars", "4 bars", "4s", "8s"]
_MELODY_MODES   = ["jigsaw", "noise", "square", "sawtooth", "palindrome", "skeleton", "skeleton_thin", "skeleton_wide"]
_MELODY_DISPLAY = ["♩ jigsaw", "✦ noise", "□ square", "/ sawtooth", "⬡ palindrome", "∿ skeleton", "⌇ sk·thin", "≋ sk·wide"]
_MELODY_COLORS  = [
    _PALETTE[8],   # jigsaw       — pale violet
    _PALETTE[5],   # noise        — indigo
    _PALETTE[3],   # square       — amber
    _PALETTE[6],   # sawtooth     — gold
    _PALETTE[7],   # palindrome   — rose gold
    _PALETTE[4],   # skeleton     — magenta
    _PALETTE[0],   # sk·thin      — deep red
    _PALETTE[1],   # sk·wide      — deep purple
]
_DD_ROW_H      = 22
_TRAIL_COL     = (240, 242, 255)   # unified trail colour: straight line + arc

# Fixed scatter-dot positions for the palette icon button (normalised 0–1)
_SCATTER_ICON_PTS = [
    (0.15, 0.28), (0.52, 0.68), (0.78, 0.22),
    (0.32, 0.78), (0.88, 0.52), (0.62, 0.38),
]


# ──────────────────────────────────────────────────── geometry helpers ──

def _btn(right_x: int, hud_y: int, w: int, h: int = 20) -> pygame.Rect:
    """Return a button Rect right-aligned at right_x, centred vertically in the HUD."""
    return pygame.Rect(right_x - w, hud_y + (_HUD_H - h) // 2, w, h)


# ────────────────────────────────────────────────── waveform builder ──

def _precompute_rms(audio: np.ndarray, w: int) -> np.ndarray:
    """Compute per-pixel RMS amplitude, normalised and lightly smoothed."""
    n   = len(audio)
    rms = np.zeros(w, dtype=np.float32)
    for px in range(w):
        s0 = int(px / w * n)
        s1 = max(s0 + 1, int((px + 1) / w * n))
        chunk = audio[s0: min(s1, n)]
        rms[px] = float(np.sqrt(np.mean(chunk ** 2)))
    rms /= rms.max() + 1e-8
    k   = max(2, w // 400)
    rms = np.convolve(rms, np.ones(k) / k, mode="same")
    return rms / (rms.max() + 1e-8)


def _build_waveform_surface(
    rms_norm: np.ndarray,
    segments: list[Segment],
    w: int,
    n_audio: int,
) -> pygame.Surface:
    """Pre-render the static waveform into a pygame Surface for fast blitting."""
    surf = pygame.Surface((w, _WAVE_H))
    surf.fill(_BG)

    for seg in segments:
        x0 = int(seg.start / n_audio * w)
        x1 = int(seg.end / n_audio * w)
        if x1 > x0:
            band = pygame.Surface((x1 - x0, _WAVE_H))
            band.fill(tuple(c // 5 for c in seg.color))
            surf.blit(band, (x0, 0))

    mid     = _WAVE_H // 2
    inner_h = _WAVE_H - 16
    for px in range(w):
        bar_h  = max(1, int(rms_norm[px] * inner_h))
        sample = int(px / w * n_audio)
        col    = (80, 80, 80)
        for seg in segments:
            if seg.start <= sample < seg.end:
                col = seg.color
                break
        pygame.draw.line(surf, col, (px, mid - bar_h // 2), (px, mid + bar_h // 2))

    for seg in segments[1:]:
        x = int(seg.start / n_audio * w)
        pygame.draw.line(surf, _DIVIDER_COL, (x, 0), (x, _WAVE_H), 1)

    return surf


# ─────────────────────────────────────────────────────── button drawing ──

def _draw_btn(
    screen: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    font: pygame.font.Font,
    fg: tuple,
    hovered: bool,
    active: bool = False,
) -> None:
    """Draw a standard text button."""
    bg     = (55, 55, 62) if hovered else ((30, 30, 36) if not active else (35, 35, 42))
    border = fg if active else (50, 50, 58)
    pygame.draw.rect(screen, bg, rect, border_radius=4)
    pygame.draw.rect(screen, border, rect, width=1, border_radius=4)
    txt = font.render(label, True, fg)
    screen.blit(txt, (
        rect.x + (rect.w - txt.get_width()) // 2,
        rect.y + (rect.h - txt.get_height()) // 2,
    ))


def _draw_palette_toggle_btn(
    screen: pygame.Surface,
    rect: pygame.Rect,
    segments: list[Segment],
    is_active: bool,
    hovered: bool,
) -> None:
    """
    Palette mode toggle button with an iconic rather than text label.

    • Inactive (waveform mode) : scatter dots in segment colours → enter palette.
    • Active   (palette mode)  : mini waveform bars               → return to waveform.
    """
    if is_active:
        bg     = (28, 28, 36) if hovered else (22, 22, 30)
        border = (197, 244, 224)
    else:
        bg     = (38, 30, 52) if hovered else (24, 18, 36)
        border = (180, 100, 240) if hovered else (130, 60, 200)

    pygame.draw.rect(screen, bg, rect, border_radius=6)
    pygame.draw.rect(screen, border, rect, width=1 if is_active else 2, border_radius=6)

    colors = [seg.color for seg in segments] if segments else [(100, 180, 200)]

    if is_active:
        # Mini waveform bars — signals "click to return to waveform"
        n_bars = min(12, rect.w - 6)
        bar_w  = max(1, (rect.w - 8) // n_bars)
        for i in range(n_bars):
            h = max(2, int(rect.h * 0.85 * (0.3 + 0.7 * abs(math.sin(i * 1.05 + 0.4)))))
            x = rect.x + 4 + i * (rect.w - 8) // n_bars
            col = colors[i % len(colors)]
            pygame.draw.line(screen, col,
                             (x, rect.centery - h // 2),
                             (x, rect.centery + h // 2),
                             max(1, bar_w - 1))
    else:
        # Scatter dots — larger and brighter to draw the eye
        for i, (fx, fy) in enumerate(_SCATTER_ICON_PTS):
            x   = int(rect.x + fx * rect.w)
            y   = int(rect.y + fy * rect.h)
            col = colors[i % len(colors)]
            r   = 4 if hovered else 3
            pygame.draw.circle(screen, col, (x, y), r)


def _draw_dropdown(
    screen: pygame.Surface,
    rect: pygame.Rect,
    options: list,
    selected_idx: int,
    open_: bool,
    font: pygame.font.Font,
    mouse_pos: tuple[int, int],
    label: str = "",
    fmt: str = ".0f",
    suffix: str = "",
    display: list[str] | None = None,
    colors: list[tuple] | None = None,
) -> None:
    """Draw dropdown. If display is given, use those strings instead of formatting options.
    If colors is given (one per option), the button and rows use per-option accent colors."""
    if display is not None:
        val_str = display[selected_idx]
    else:
        val_str = format(options[selected_idx], fmt) + suffix
    btn_text  = f"{label}{val_str} ▾" if label else f"{val_str} ▾"
    hov       = rect.collidepoint(mouse_pos)
    btn_col   = colors[selected_idx] if colors else (180, 182, 196)
    _draw_btn(screen, rect, btn_text, font, btn_col, hov)

    if not open_:
        return

    n         = len(options)
    list_h    = n * _DD_ROW_H
    list_rect = pygame.Rect(rect.x, rect.y - list_h, rect.w, list_h)

    pygame.draw.rect(screen, (18, 18, 24), list_rect, border_radius=4)
    pygame.draw.rect(screen, (70, 72, 92), list_rect, width=1, border_radius=4)

    for i in range(n):
        row     = pygame.Rect(rect.x + 1, rect.y - (n - i) * _DD_ROW_H, rect.w - 2, _DD_ROW_H)
        row_hov = row.collidepoint(mouse_pos)
        is_sel  = (i == selected_idx)
        bg      = (55, 56, 70) if row_hov else ((38, 38, 50) if is_sel else (18, 18, 24))
        pygame.draw.rect(screen, bg, row)

        if colors:
            accent = colors[i]
            # colored left bar
            bar = pygame.Rect(row.x + 1, row.y + 3, 3, row.h - 6)
            pygame.draw.rect(screen, accent, bar, border_radius=1)
            # text: full accent when hovered/selected, readable muted tone otherwise.
            # Clamp to [70, 180] so dark palette colours stay legible on dark bg.
            dim = tuple(min(180, max(70, int(c * 0.5 + 55))) for c in accent)
            col = accent if (row_hov or is_sel) else dim
            text_x = row.x + 14
        else:
            col    = (220, 220, 230) if (row_hov or is_sel) else (110, 112, 130)
            text_x = row.x + 8

        if display is not None:
            row_text = f"{label}{display[i]}"
        else:
            row_text = f"{label}{format(options[i], fmt)}{suffix}"
        txt = font.render(row_text, True, col)
        screen.blit(txt, (text_x, row.y + (row.h - txt.get_height()) // 2))


def _draw_playhead_marker(
    screen: pygame.Surface,
    x: int,
    y: int,
    col: tuple = (240, 242, 255),
) -> None:
    """Small right-pointing triangle centred at (x, y)."""
    s = 5
    pygame.draw.polygon(screen, col, [(x + s, y), (x - s, y - s), (x - s, y + s)])


def _draw_star(
    screen: pygame.Surface,
    x: int,
    y: int,
    r: int = 6,
    col: tuple = (240, 242, 255),
) -> None:
    """5-pointed star outline centred at (x, y)."""
    pts = []
    for i in range(10):
        a  = -math.pi / 2 + i * math.pi / 5
        ri = r if i % 2 == 0 else int(r * 0.42)
        pts.append((x + ri * math.cos(a), y + ri * math.sin(a)))
    pygame.draw.polygon(screen, col, pts, 1)


def _arc_pt(x0: int, x1: int, peak_y: int, base_y: int, t: float) -> tuple[int, int]:
    """
    Return (x, y) on the sin²-arch at linear parameter t ∈ [0, 1].

    The arch rises as sin²(π·t): horizontal tangents at both endpoints so the
    star enters and leaves the curve gracefully without a sharp corner.
    """
    x = x0 + (x1 - x0) * t
    y = base_y + (peak_y - base_y) * math.sin(math.pi * t) ** 2
    return int(x), int(y)


def _draw_arc(
    screen: pygame.Surface,
    x0: int, x1: int,
    peak_y: int, base_y: int,
    col: tuple,
    t_max: float = 1.0,
    steps: int = 56,
) -> None:
    """
    Draw a sin²-arch from (x0, base_y) to (x1, base_y), peaking at peak_y.

    y = base_y + (peak_y − base_y) · sin²(π·t)

    This profile has dy/dt = 0 at t = 0 and t = 1 (horizontal tangents at both
    endpoints), giving a graceful entry and exit rather than a sharp V or
    semicircle shape.  t_max < 1 renders only part of the arc (used while the
    star is mid-animation).
    """
    prev = None
    for i in range(steps + 1):
        t = i / steps
        if t > t_max:
            break
        pt = _arc_pt(x0, x1, peak_y, base_y, t)
        if prev:
            pygame.draw.line(screen, col, prev, pt, 1)
        prev = pt


# ──────────────────────────────────────────────────────────────── app ──

class PaletteApp:
    """
    Main application: manages three views and coordinates audio engines.

    Views
    -----
    granular  Waveform + hover-to-play granular synthesis.
    original  Waveform + linear playback with click-to-seek.
    palette   2-D scatter of segments by timbral similarity.
    """

    def __init__(
        self,
        audio: np.ndarray,
        sr: int,
        segments: list[Segment],
        audio_path: str,
        width: int = 1280,
        pen: float = 10.0,
    ):
        self.audio       = audio
        self.sr          = sr
        self.segments    = segments
        self._audio_path = audio_path
        self.W           = width
        self.H           = _WAVE_H + _HUD_H
        self._pen        = pen

        # Playback state
        self._active_seg: int | None = None
        self._playing      = True
        self._mode         = "granular"   # "granular" | "original" | "palette"
        self._synth_mode   = "jigsaw"     # "jigsaw" | "noise" | "square" | "sawtooth" | "palindrome"
        self._orig_playing = True
        self._playhead: int = 0

        # Debounce segment changes: only call set_segment after cursor settles
        self._hover_seg:      int | None = None
        self._hover_t:        float      = 0.0
        self._last_fired_seg: int | None = None
        self._locked_seg:     int | None = None   # click-to-lock segment

        # Granular traveller: rolling ribbon trail
        self._star_trail:     list      = []   # [(gx, gy, time), …] recent star positions
        self._prev_chunk_x:   int       = -1   # star gx from last frame (for jump detection)
        self._prev_cwt:       float     = -1.0 # engine chunk_wall_time from last frame
        self._prev_arc_seg:   int | None = None
        self._trail_skip:     int       = 0    # frames to skip after segment activation
        self._arc_count:      int       = 0    # jump count this segment (drives arc height)
        self._jump_anim:      dict | None = None  # active jump arc animation

        # Resegmentation state
        self._segmenting = False
        self._pending_segments: list[Segment] | None = None

        # Penalty dropdown
        try:
            self._pen_sel = _PEN_OPTIONS.index(pen)
        except ValueError:
            _PEN_OPTIONS.append(pen)
            _PEN_OPTIONS.sort()
            self._pen_sel = _PEN_OPTIONS.index(pen)
        self._dd_open = False

        # Chunk size dropdown
        self._chunk_sel      = 0   # default: "auto"
        self._chunk_dd_open  = False

        # Synth mode dropdown
        self._melody_sel     = 0   # index into _MELODY_MODES; default: "jigsaw"
        self._melody_dd_open = False

        # Palette scatter: screen-space positions for each segment circle
        self._scatter_pos: list[tuple[int, int]] = []

        print("Precomputing waveform…")
        self._rms_norm  = _precompute_rms(audio, width)
        self._wave_surf: pygame.Surface | None = None

        print("Computing palette scatter…")
        self._compute_scatter()

        self.granular = GranularEngine(sr=sr)
        self.linear   = LinearEngine(audio, sr)
        self.melody   = MelodyEngine(sr=sr)

    # ────────────────────────────────────────────────────────── run ──

    def run(self) -> None:
        """Initialise pygame, start audio engines, and enter the render loop."""
        pygame.init()
        pygame.display.set_caption("Palette")
        _icon_path = Path(__file__).parent / "icon.png"
        if _icon_path.exists():
            pygame.display.set_icon(pygame.image.load(str(_icon_path)))
        screen  = pygame.display.set_mode((self.W, self.H))
        font_sm = pygame.font.SysFont("monospace", 12)
        font_md = pygame.font.SysFont("monospace", 13, bold=True)
        clock   = pygame.time.Clock()

        hud_y = _WAVE_H
        # Palette button: centered in HUD
        btn_palette  = pygame.Rect(self.W // 2 - 40, hud_y + (_HUD_H - 32) // 2, 80, 32)
        # Wind button: just right of palette button
        btn_melody     = pygame.Rect(self.W // 2 + 46, hud_y + (_HUD_H - 32) // 2, 96, 32)
        # Utility buttons: right side
        r = self.W - 10
        btn_orig     = _btn(r, hud_y, 76) ; r -= 80
        btn_stop     = _btn(r, hud_y, 60) ; r -= 64
        btn_dd       = _btn(r, hud_y, 104) ; r -= 108   # wider for "penalty N"
        btn_chunk_dd = _btn(r, hud_y, 114)

        self._wave_surf = _build_waveform_surface(
            self._rms_norm, self.segments, self.W, len(self.audio)
        )
        self._trail_surf = pygame.Surface((self.W, _WAVE_H), pygame.SRCALPHA)

        print("Starting audio engines…")
        self.granular.start()
        self.granular.set_chunk_mode(_CHUNK_KEYS[self._chunk_sel])
        self.melody.start()

        running = True
        while running:
            mp = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        self._toggle_pause()

                elif event.type == pygame.MOUSEMOTION:
                    if self._mode == "palette":
                        self._on_palette_hover(event.pos)
                    else:
                        self._on_hover(event.pos)

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    dd_option        = self._dd_option_at(mp, btn_dd)          if self._dd_open        else None
                    chunk_dd_option  = self._chunk_option_at(mp, btn_chunk_dd) if self._chunk_dd_open  else None
                    melody_dd_option = self._melody_option_at(mp, btn_melody)  if self._melody_dd_open else None

                    if dd_option is not None:
                        self._select_pen(dd_option)
                    elif chunk_dd_option is not None:
                        self._select_chunk(chunk_dd_option)
                    elif melody_dd_option is not None:
                        self._select_melody(melody_dd_option)
                    elif btn_palette.collidepoint(mp):
                        self._dd_open = self._chunk_dd_open = self._melody_dd_open = False
                        self._toggle_palette()
                    elif btn_melody.collidepoint(mp):
                        self._melody_dd_open = not self._melody_dd_open
                        self._dd_open = self._chunk_dd_open = False
                    elif btn_dd.collidepoint(mp):
                        self._dd_open        = not self._dd_open
                        self._chunk_dd_open  = False
                        self._melody_dd_open = False
                    elif btn_chunk_dd.collidepoint(mp) and self._synth_mode == "jigsaw":
                        self._chunk_dd_open  = not self._chunk_dd_open
                        self._dd_open        = False
                        self._melody_dd_open = False
                    elif btn_orig.collidepoint(mp):
                        self._dd_open = self._chunk_dd_open = self._melody_dd_open = False
                        self._toggle_mode()
                    elif btn_stop.collidepoint(mp):
                        self._dd_open = self._chunk_dd_open = self._melody_dd_open = False
                        self._toggle_pause()
                    elif my < _WAVE_H and self._mode == "granular":
                        self._dd_open = self._chunk_dd_open = self._melody_dd_open = False
                        self._on_waveform_click_granular(mx)
                    elif my < _WAVE_H and self._mode == "palette":
                        self._dd_open = self._chunk_dd_open = self._melody_dd_open = False
                        self._on_palette_click(mx, my)
                    elif my < _WAVE_H and self._mode == "original":
                        self._dd_open = self._chunk_dd_open = self._melody_dd_open = False
                        self._on_waveform_click(mx)
                    else:
                        self._dd_open = self._chunk_dd_open = self._melody_dd_open = False

            # Apply completed resegmentation
            if self._pending_segments is not None:
                self._apply_segments(self._pending_segments)
                self._pending_segments = None

            # Sync playhead from linear engine
            if self._mode == "original":
                self._playhead = self.linear.position

            # In palette+original: sync playhead and highlight the playing segment
            if self._mode == "palette" and getattr(self, "_pre_palette_mode", None) == "original":
                self._playhead = self.linear.position
                for i, seg in enumerate(self.segments):
                    if seg.start <= self._playhead < seg.end:
                        self._active_seg = i
                        break

            # Fire synthesis after cursor dwell (debounce rapid sweeps)
            if self._mode in ("granular", "palette"):
                self._fire_hover_if_settled()

            # Render
            screen.fill(_BG)
            if self._mode == "palette":
                self._draw_palette_scatter(screen, font_sm, mp)
            else:
                screen.blit(self._wave_surf, (0, 0))

            self._draw_overlay(screen, font_sm, font_md, hud_y, mp,
                               btn_stop, btn_orig, btn_dd, btn_chunk_dd, btn_palette,
                               btn_melody)
            pygame.display.flip()
            clock.tick(60)

        self.granular.stop()
        self.melody.stop()
        self.linear.stop()
        pygame.quit()

    # ─────────────────────────────────────────── mode / playback ──

    def _toggle_palette(self) -> None:
        """Toggle between the 2-D palette scatter view and granular/original waveform."""
        if self._mode == "palette":
            self._mode = getattr(self, "_pre_palette_mode", "granular")
            if self._locked_seg is None:
                self._active_seg = None
        else:
            self._pre_palette_mode = self._mode   # remember "granular" or "original"
            was_granular           = (self._mode == "granular")
            self._last_fired_seg   = None
            self._mode             = "palette"
            if was_granular:
                if self._locked_seg is None:
                    self.granular.mute()
                    self.melody.mute()
                    self._active_seg = None
                else:
                    self._active_seg = self._locked_seg
            else:
                # came from original: mute both synthesis engines
                self.granular.mute()
                self.melody.mute()

    def _toggle_mode(self) -> None:
        """Toggle between original linear playback and granular waveform."""
        if self._mode == "palette":
            # Flip the underlying mode while staying in palette view
            pre = getattr(self, "_pre_palette_mode", "granular")
            if pre == "original":
                self._pre_palette_mode = "granular"
                self.linear.pause()
                # Don't auto-unmute granular — user must hover a segment to start synthesis
            else:
                self._pre_palette_mode = "original"
                self._locked_seg       = None
                self.granular.mute()
                self.melody.mute()
                self.linear.play(self._playhead)
                if not self._orig_playing:
                    self.linear.pause()
        elif self._mode == "original":
            self._mode = "granular"
            self.linear.pause()
            # Don't auto-unmute granular — user must hover a segment to start synthesis
        else:
            self._mode       = "original"
            self._locked_seg = None
            self.granular.mute()
            self.melody.mute()
            self.linear.play(self._playhead)
            if not self._orig_playing:
                self.linear.pause()

    def _melody_option_at(self, mp: tuple[int, int], btn: pygame.Rect) -> int | None:
        """Return the index of the hovered melody-mode option, or None."""
        n = len(_MELODY_MODES)
        for i in range(n):
            row = pygame.Rect(btn.x, btn.y - (n - i) * _DD_ROW_H, btn.w, _DD_ROW_H)
            if row.collidepoint(mp):
                return i
        return None

    def _select_melody(self, idx: int) -> None:
        """Switch synthesis mode from the melody dropdown."""
        self._melody_dd_open = False
        if idx == self._melody_sel:
            return
        self._melody_sel  = idx
        new_mode          = _MELODY_MODES[idx]
        self._synth_mode  = new_mode
        if new_mode == "jigsaw":
            self.melody.mute()
            if self._playing and self._active_seg is not None:
                seg = self.segments[self._active_seg]
                self.granular.set_segment(self.audio[seg.start: seg.end])
                self.granular.unmute()
            else:
                self._last_fired_seg = None
        else:
            self.granular.mute()
            self.melody.set_wave_type(new_mode)
            if self._playing and self._active_seg is not None:
                seg = self.segments[self._active_seg]
                self.melody.set_segment(self.audio[seg.start: seg.end],
                                        self.melody.unmute)

    def _toggle_pause(self) -> None:
        """Pause or resume the active playback engine."""
        if self._mode == "palette" and getattr(self, "_pre_palette_mode", "granular") == "original":
            self._orig_playing = not self._orig_playing
            if self._orig_playing:
                self.linear.resume()
            else:
                self.linear.pause()
        elif self._mode in ("granular", "palette"):
            self._playing = not self._playing
            if self._playing:
                if self._active_seg is not None:
                    self._last_fired_seg = None   # force bundle reload on next hover
                    if self._synth_mode != "jigsaw":
                        self.melody.unmute()
                    else:
                        self.granular.unmute()
                # else: no active seg yet; hover will unmute when user selects one
            else:
                if self._synth_mode != "jigsaw":
                    self.melody.mute()
                else:
                    self.granular.mute()
        else:
            self._orig_playing = not self._orig_playing
            if self._orig_playing:
                self.linear.resume()
            else:
                self.linear.pause()

    # ────────────────────────────────────────────── interaction ──

    def _on_hover(self, pos: tuple[int, int]) -> None:
        """Waveform hover: if unlocked, select the segment under the cursor."""
        mx, my = pos
        if not (0 <= my < _WAVE_H):
            return
        if self._mode == "granular" and self._locked_seg is not None:
            return   # locked — ignore hover
        n      = len(self.audio)
        sample = int(mx / self.W * n)
        for i, seg in enumerate(self.segments):
            if seg.start <= sample < seg.end:
                if self._mode == "granular":
                    self._active_seg = i
                    self._record_hover(i)
                elif self._mode == "original":
                    self._active_seg = i
                break

    def _on_palette_hover(self, pos: tuple[int, int]) -> None:
        """Palette hover: find the nearest circle and record hover intent."""
        if self._locked_seg is not None:
            return   # locked — ignore hover
        if getattr(self, "_pre_palette_mode", "granular") == "original":
            return   # original mode drives active_seg from playhead, not cursor
        mx, my = pos
        if my >= _WAVE_H:
            return
        best_i, best_d2 = None, float("inf")
        for i, (px, py) in enumerate(self._scatter_pos):
            r  = self._circle_radius(i)
            d2 = (mx - px) ** 2 + (my - py) ** 2
            if d2 < (r + 10) ** 2 and d2 < best_d2:
                best_d2 = d2
                best_i  = i
        self._active_seg = best_i
        self._record_hover(best_i)

    def _record_hover(self, seg_idx: int | None) -> None:
        """Note which segment the cursor is over; actual synthesis fires after dwell."""
        if seg_idx != self._hover_seg:
            self._hover_seg = seg_idx
            self._hover_t   = time.monotonic()

    def _fire_hover_if_settled(self, dwell: float = 0.08) -> None:
        """
        Trigger synthesis once the cursor has dwelled on a segment for `dwell` seconds.
        Rapid sweeps never fire set_segment, eliminating flush-induced clicks.
        """
        if self._hover_seg is None:
            if self._active_seg is not None:
                pass   # cursor left all segments — mute handled elsewhere
            return
        if time.monotonic() - self._hover_t < dwell:
            return
        i = self._hover_seg
        if i == self._active_seg and i is not None:
            seg = self.segments[i]
            # Only re-trigger if this is a new synthesis target
            if not hasattr(self, '_last_fired_seg') or self._last_fired_seg != i:
                self._last_fired_seg = i
                if self._playing:
                    if self._synth_mode != "jigsaw":
                        self.melody.set_wave_type(self._synth_mode)
                        self.melody.set_segment(self.audio[seg.start: seg.end],
                                                self.melody.unmute)
                    else:
                        self.granular.set_segment(self.audio[seg.start: seg.end])
                        self.granular.unmute()
        elif self._hover_seg is None:
            if self._synth_mode != "jigsaw":
                self.melody.mute()
            else:
                self.granular.mute()

    def _on_waveform_click_granular(self, mx: int) -> None:
        """Click in granular/wind mode: toggle lock on the segment under the cursor."""
        n      = len(self.audio)
        sample = int(mx / self.W * n)
        for i, seg in enumerate(self.segments):
            if seg.start <= sample < seg.end:
                if self._locked_seg == i:
                    self._locked_seg = None          # same segment → unlock
                else:
                    self._locked_seg = i
                    self._active_seg = i
                    if self._playing and self._last_fired_seg != i:
                        self._last_fired_seg = i
                        if self._synth_mode != "jigsaw":
                            self.melody.mute()
                            self.melody.set_wave_type(self._synth_mode)
                            self.melody.set_segment(self.audio[seg.start: seg.end],
                                                    self.melody.unmute)
                        else:
                            self.granular.set_segment(self.audio[seg.start: seg.end])
                            self.granular.unmute()
                break

    def _on_palette_click(self, mx: int, my: int) -> None:
        """Click in palette mode: seek (original) or lock/unlock (granular)."""
        best_i, best_d2 = None, float("inf")
        for i, (px, py) in enumerate(self._scatter_pos):
            r  = self._circle_radius(i)
            d2 = (mx - px) ** 2 + (my - py) ** 2
            if d2 < (r + 10) ** 2 and d2 < best_d2:
                best_d2 = d2
                best_i  = i
        if best_i is None:
            return

        if getattr(self, "_pre_palette_mode", "granular") == "original":
            # Seek to segment start and resume, same as waveform click in original mode
            seg = self.segments[best_i]
            self._playhead = seg.start
            self.linear.seek(seg.start)
            if not self.linear.is_playing and self._orig_playing:
                self.linear.resume()
        else:
            # Palette (granular or wind): toggle lock
            if self._locked_seg == best_i:
                self._locked_seg = None
            else:
                self._locked_seg = best_i
                self._active_seg = best_i
                if self._playing and self._last_fired_seg != best_i:
                    self._last_fired_seg = best_i
                    seg = self.segments[best_i]
                    if self._synth_mode != "jigsaw":
                        self.melody.mute()
                        self.melody.set_wave_type(self._synth_mode)
                        self.melody.set_segment(self.audio[seg.start: seg.end],
                                                self.melody.unmute)
                    else:
                        self.granular.set_segment(self.audio[seg.start: seg.end])
                        self.granular.unmute()

    def _on_waveform_click(self, mx: int) -> None:
        """Seek to the clicked position during original playback."""
        n      = len(self.audio)
        sample = int(mx / self.W * n)
        self._playhead = sample
        self.linear.seek(sample)
        if not self.linear.is_playing and self._orig_playing:
            self.linear.resume()

    # ──────────────────────────────────────── penalty / dropdown ──

    def _dd_option_at(self, mp: tuple[int, int], btn_dd: pygame.Rect) -> int | None:
        """Return the index of the hovered penalty option, or None."""
        n = len(_PEN_OPTIONS)
        for i in range(n):
            row = pygame.Rect(btn_dd.x, btn_dd.y - (n - i) * _DD_ROW_H, btn_dd.w, _DD_ROW_H)
            if row.collidepoint(mp):
                return i
        return None

    def _select_pen(self, idx: int) -> None:
        self._dd_open = self._chunk_dd_open = False
        if idx == self._pen_sel:
            return
        self._pen_sel = idx
        self._pen     = _PEN_OPTIONS[idx]
        self._start_resegment()

    def _start_resegment(self) -> None:
        self._segmenting = True
        threading.Thread(target=self._resegment_bg, daemon=True).start()

    def _resegment_bg(self) -> None:
        from .segment import segment_audio
        from . import cache
        segs = cache.load(self._audio_path, self._pen)
        if segs is None:
            segs = segment_audio(self.audio, self.sr, pen=self._pen)
            cache.save(self._audio_path, self._pen, segs)
        self._pending_segments = segs
        self._segmenting       = False

    def _apply_segments(self, segs: list[Segment]) -> None:
        """Apply a new segment set: recompute scatter (updates colours), then rebuild waveform."""
        self.segments    = segs
        self._active_seg = None
        self._locked_seg = None
        self._star_trail.clear()
        self._prev_chunk_x   = -1
        self._prev_cwt       = -1.0
        self._prev_arc_seg   = None
        self._trail_skip     = 0
        self._arc_count      = 0
        self._jump_anim      = None
        self._compute_scatter()          # updates seg.color via shared PCA
        self._wave_surf  = _build_waveform_surface(
            self._rms_norm, segs, self.W, len(self.audio)
        )
        if self._mode in ("granular", "palette"):
            self.granular.mute()
            self.melody.mute()
            self._playing = True

    # ──────────────────────────────────────── chunk size / dropdown ──

    def _chunk_option_at(self, mp: tuple[int, int], btn: pygame.Rect) -> int | None:
        """Return the index of the hovered chunk option, or None."""
        n = len(_CHUNK_KEYS)
        for i in range(n):
            row = pygame.Rect(btn.x, btn.y - (n - i) * _DD_ROW_H, btn.w, _DD_ROW_H)
            if row.collidepoint(mp):
                return i
        return None

    def _select_chunk(self, idx: int) -> None:
        self._dd_open = self._chunk_dd_open = False
        if idx == self._chunk_sel:
            return
        self._chunk_sel = idx
        self.granular.set_chunk_mode(_CHUNK_KEYS[idx])

    # ─────────────────────────────────────────── palette scatter ──

    def _compute_scatter(self) -> None:
        """
        Project segments into 2-D using PCA of their mean MFCCs, then map to
        screen pixel coordinates within the waveform area.

        Crucially, segment colours are also derived from these same PCA coords
        so the colour grid is guaranteed to be aligned with scatter positions —
        one PCA fit drives both views.
        Called once at startup and again after each resegmentation.
        """
        import librosa
        from sklearn.decomposition import PCA
        from .segment import _bilinear_color

        n = len(self.segments)
        if n == 0:
            self._scatter_pos = []
            return

        hop = 512
        mfcc = librosa.feature.mfcc(y=self.audio, sr=self.sr, n_mfcc=13, hop_length=hop)

        mean_mfccs = []
        for seg in self.segments:
            f0 = seg.start // hop
            f1 = seg.end   // hop
            f1 = max(f0 + 1, min(f1, mfcc.shape[1]))
            mean_mfccs.append(mfcc[:, f0:f1].mean(axis=1))

        arr = np.array(mean_mfccs)

        if n == 1:
            coords = np.zeros((1, 2))
        elif n == 2:
            c1d    = PCA(n_components=1).fit_transform(arr).ravel()
            coords = np.column_stack([c1d, np.zeros(2)])
        else:
            coords = PCA(n_components=2).fit_transform(arr)

        def _norm(v: np.ndarray) -> np.ndarray:
            lo, hi = v.min(), v.max()
            return (v - lo) / (hi - lo + 1e-8)

        t1 = _norm(coords[:, 0])
        t2 = _norm(coords[:, 1]) if n > 2 else np.full(n, 0.5)

        # Update segment colours from this same PCA so colour ↔ position align exactly
        for i, seg in enumerate(self.segments):
            seg.color = _bilinear_color(float(t1[i]), float(t2[i]))

        margin = 60
        pw = self.W - 2 * margin
        ph = _WAVE_H - 2 * margin

        x_lo, x_hi = coords[:, 0].min(), coords[:, 0].max()
        y_lo, y_hi = coords[:, 1].min(), coords[:, 1].max()
        xr = max(x_hi - x_lo, 1e-8)
        yr = max(y_hi - y_lo, 1e-8)

        self._scatter_pos = [
            (int(margin + (coords[i, 0] - x_lo) / xr * pw),
             int(margin + (coords[i, 1] - y_lo) / yr * ph))
            for i in range(n)
        ]

    def _circle_radius(self, i: int) -> int:
        """Circle radius proportional to sqrt(segment duration), clamped to [8, 28]."""
        dur = (self.segments[i].end - self.segments[i].start) / self.sr
        return max(8, min(28, int(5 * dur ** 0.5)))

    # ──────────────────────────────────────────────────── drawing ──

    def _draw_palette_scatter(
        self,
        screen: pygame.Surface,
        font_sm: pygame.font.Font,
        mp: tuple[int, int],
    ) -> None:
        """
        Render the 2-D scatter view.

        Each segment is a circle: area ∝ duration, colour = timbral colour.
        Hovering/active circle shows a soft glow and a label with duration.
        In original mode, the active circle gets an animated ring on top of the glow.
        """
        is_orig_palette = (getattr(self, "_pre_palette_mode", "granular") == "original")
        t = time.monotonic()

        # Pass 1: glow halos (drawn first so they appear behind all dots)
        for i, (px, py) in enumerate(self._scatter_pos):
            if i != self._active_seg:
                continue
            seg = self.segments[i]
            r   = self._circle_radius(i)
            cr, cg, cb = seg.color
            glow_r = r + 10
            glow   = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
            pygame.draw.circle(glow, (cr, cg, cb, 35), (glow_r, glow_r), glow_r)
            screen.blit(glow, (px - glow_r, py - glow_r))

        # Pass 2: all circles
        for i, (px, py) in enumerate(self._scatter_pos):
            seg = self.segments[i]
            r   = self._circle_radius(i)
            pygame.draw.circle(screen, seg.color, (px, py), r)
            pygame.draw.circle(screen, (0, 0, 0), (px, py), r, 1)

        # Pass 3: rings and labels — drawn last so they sit on top of every dot
        for i, (px, py) in enumerate(self._scatter_pos):
            seg       = self.segments[i]
            r         = self._circle_radius(i)
            is_active = (i == self._active_seg)

            # Animated pulse ring for active circle — original mode tracks playhead;
            # granular mode pulses for hovered/locked circle while playing
            if is_active and is_orig_palette:
                pulse  = r + 5 + int(3 * abs(math.sin(t * 2.5)))
                bright = tuple(min(255, c + 80) for c in seg.color)
                pygame.draw.circle(screen, bright, (px, py), pulse, 2)
            elif is_active and not is_orig_palette and self._playing:
                pulse  = r + 4 + int(3 * abs(math.sin(t * 2.5)))
                bright = tuple(min(255, c + 100) for c in seg.color)
                pygame.draw.circle(screen, bright, (px, py), pulse, 2)

            # Static lock ring (granular mode, not already covered by pulse)
            if self._locked_seg == i and not is_orig_palette and not is_active:
                bright = tuple(min(255, c + 100) for c in seg.color)
                pygame.draw.circle(screen, bright, (px, py), r + 4, 2)

            # Label under active circle
            if is_active:
                dur = (seg.end - seg.start) / self.sr
                lbl = font_sm.render(f"{seg.label}  {dur:.1f}s", True, seg.color)
                screen.blit(lbl, (px - lbl.get_width() // 2, py + r + 5))

    def _draw_overlay(
        self,
        screen: pygame.Surface,
        font_sm: pygame.font.Font,
        font_md: pygame.font.Font,
        hud_y: int,
        mp: tuple[int, int],
        btn_stop, btn_orig, btn_dd, btn_chunk_dd, btn_palette, btn_melody,
    ) -> None:
        """Draw dynamic overlays (active highlight, playhead, HUD strip, buttons)."""
        n = len(self.audio)

        # ── Waveform-area overlays (not in palette mode) ──
        if self._mode != "palette":
            hi_seg_idx = self._active_seg
            if self._mode == "original":
                for i, seg in enumerate(self.segments):
                    if seg.start <= self._playhead < seg.end:
                        hi_seg_idx = i
                        break

            if hi_seg_idx is not None:
                seg = self.segments[hi_seg_idx]
                x0  = int(seg.start / n * self.W)
                x1  = int(seg.end   / n * self.W)
                if x1 > x0:
                    ov = pygame.Surface((x1 - x0, _WAVE_H), pygame.SRCALPHA)
                    rr, gg, bb = seg.color
                    ov.fill((rr, gg, bb, 28))
                    screen.blit(ov, (x0, 0))

            # Lock overlay: bright border + stronger fill when a segment is locked
            if self._locked_seg is not None and self._mode == "granular":
                ls  = self.segments[self._locked_seg]
                lx0 = int(ls.start / n * self.W)
                lx1 = int(ls.end   / n * self.W)
                if lx1 > lx0:
                    lock_fill = pygame.Surface((lx1 - lx0, _WAVE_H), pygame.SRCALPHA)
                    lr, lg, lb = ls.color
                    lock_fill.fill((lr, lg, lb, 45))
                    screen.blit(lock_fill, (lx0, 0))
                    bright = tuple(min(255, c + 100) for c in ls.color)
                    pygame.draw.rect(screen, bright, (lx0, 0, lx1 - lx0, _WAVE_H), 2)
                    # Lock icon in top-left of segment
                    pygame.draw.circle(screen, bright, (lx0 + 10, 10), 5)
                    pygame.draw.circle(screen, _BG,    (lx0 + 10, 10), 3)

            mid = _WAVE_H // 2

            if self._mode == "original":
                ph_x = int(self._playhead / n * self.W)
                # Dim overlay for played portion
                if ph_x > 0:
                    dim = pygame.Surface((ph_x, _WAVE_H), pygame.SRCALPHA)
                    dim.fill((0, 0, 0, 90))
                    screen.blit(dim, (0, 0))
                # White trail line + star marker
                if ph_x > 0:
                    pygame.draw.line(screen, _TRAIL_COL, (0, mid), (ph_x, mid), 1)
                _draw_star(screen, ph_x, mid)

            elif self._mode == "granular" and self._active_seg is not None:
                seg     = self.segments[self._active_seg]
                seg_len = max(1, seg.end - seg.start)
                sx0     = int(seg.start / n * self.W)
                sx1     = int(seg.end   / n * self.W)

                if self._synth_mode != "jigsaw":
                    # Noise/square/sawtooth: star fixed at segment center, no trail
                    gx = (sx0 + sx1) // 2
                    _draw_star(screen, gx, mid, col=_TRAIL_COL)
                else:
                    now_t = time.monotonic()

                    # Interpolated star position within current chunk
                    cpos  = self.granular.chunk_pos
                    cwt   = self.granular.chunk_wall_time
                    cdur  = self.granular.chunk_dur_samp
                    if cdur > 0 and cwt > 0:
                        elapsed_samp = int((now_t - cwt) * self.sr)
                        anim_pos = (cpos + min(elapsed_samp, cdur)) % seg_len
                    else:
                        anim_pos = cpos
                    gx_raw = max(sx0, min(sx0 + int(cpos     / seg_len * (sx1 - sx0)), sx1))
                    gx_fwd = max(sx0, min(sx0 + int(anim_pos / seg_len * (sx1 - sx0)), sx1))

                    # Reset ribbon on segment change; skip first frames to avoid stray arc
                    if self._active_seg != self._prev_arc_seg:
                        self._star_trail.clear()
                        self._prev_chunk_x = -1
                        self._prev_cwt     = -1.0
                        self._prev_arc_seg = self._active_seg
                        self._trail_skip   = 4
                        self._arc_count    = 0
                        self._jump_anim    = None

                    if self._trail_skip > 0:
                        self._trail_skip   -= 1
                        self._prev_chunk_x  = gx_raw
                        self._prev_cwt      = cwt
                    else:
                        new_chunk = (cwt != self._prev_cwt and self._prev_cwt >= 0)
                        if new_chunk:
                            # Interrupt any in-progress animation cleanly
                            if self._jump_anim is not None:
                                self._arc_count += 1
                                self._jump_anim  = None
                            # Start a jump animation to the new chunk position
                            if self._prev_chunk_x >= 0:
                                _arc_period = 10
                                _t   = (self._arc_count % _arc_period) / _arc_period
                                _tri = 1.0 - abs(2 * _t - 1)
                                arc_h  = max(14, int(14 + (mid - 14) // 3 * _tri
                                                     * np.random.uniform(0.65, 1.25)))
                                side   = 1 if np.random.random() < 0.5 else -1
                                self._jump_anim = {
                                    "x0": self._prev_chunk_x, "x1": gx_raw,
                                    "peak_y": mid + side * arc_h,
                                    "born": now_t, "dur": 0.38,
                                }
                            self._prev_cwt     = cwt
                            self._prev_chunk_x = gx_raw
                        else:
                            # While not animating, watch for in-chunk segment wrap
                            if self._jump_anim is None:
                                seg_w = max(1, sx1 - sx0)
                                if (self._prev_chunk_x >= 0
                                        and gx_fwd < self._prev_chunk_x - seg_w * 0.2):
                                    _arc_period = 10
                                    _t   = (self._arc_count % _arc_period) / _arc_period
                                    _tri = 1.0 - abs(2 * _t - 1)
                                    arc_h  = max(14, int(14 + (mid - 14) // 3 * _tri
                                                         * np.random.uniform(0.65, 1.25)))
                                    side   = 1 if np.random.random() < 0.5 else -1
                                    self._jump_anim = {
                                        "x0": self._prev_chunk_x, "x1": gx_fwd,
                                        "peak_y": mid + side * arc_h,
                                        "born": now_t, "dur": 0.38,
                                    }
                                self._prev_chunk_x = gx_fwd

                    # Resolve star position: travel along arc while animating
                    if self._jump_anim is not None:
                        ja     = self._jump_anim
                        t_anim = min(1.0, (now_t - ja["born"]) / ja["dur"])
                        t_ease = t_anim * t_anim * (3 - 2 * t_anim)
                        gx, gy = _arc_pt(ja["x0"], ja["x1"], ja["peak_y"], mid, t_ease)
                        if t_anim >= 1.0:
                            self._arc_count += 1
                            self._jump_anim  = None
                            gx, gy = gx_fwd, mid
                    else:
                        gx, gy = gx_fwd, mid

                    # Append current star position to the rolling ribbon
                    self._star_trail.append((gx, gy, now_t))
                    if len(self._star_trail) > 500:
                        self._star_trail = self._star_trail[-500:]

                    # Draw glowing ribbon: three overdraw passes (wide+dim → thin+bright)
                    self._trail_surf.fill((0, 0, 0, 0))
                    pts = self._star_trail
                    for width, a_scale in ((5, 0.10), (3, 0.30), (1, 1.0)):
                        prev = None
                        for (px, py, pt) in pts:
                            age  = now_t - pt
                            fade = (max(0.0, 1.0 - age / 25.0)) ** 0.5
                            if fade < 0.02:
                                prev = None   # break ribbon at stale points
                                continue
                            alpha = int(fade * 210 * a_scale)
                            if prev is not None:
                                pygame.draw.line(self._trail_surf,
                                                 (*_TRAIL_COL, min(255, alpha)),
                                                 prev, (px, py), width)
                            prev = (px, py)
                    screen.blit(self._trail_surf, (0, 0))

                    # Star
                    _draw_star(screen, gx, gy, col=_TRAIL_COL)
        else:
            hi_seg_idx = self._active_seg

        # ── HUD strip ──
        pygame.draw.rect(screen, (12, 12, 16), (0, hud_y, self.W, _HUD_H))
        pygame.draw.line(screen, _SEPARATOR_COL, (0, hud_y), (self.W, hud_y), 1)

        # Segment info (left of HUD)
        info_x = 10
        if hi_seg_idx is not None:
            seg = self.segments[hi_seg_idx]
            dur = (seg.end - seg.start) / self.sr
            lock_prefix = "⬤ " if (self._locked_seg == hi_seg_idx) else ""
            if self._mode == "original":
                t    = self._playhead / self.sr
                info = f"{lock_prefix}{seg.label}  ▶ {t:.1f}s  ({seg.start/self.sr:.1f}–{seg.end/self.sr:.1f}s, {dur:.1f}s)"
            else:
                info = f"{lock_prefix}{seg.label}  {seg.start/self.sr:.2f}–{seg.end/self.sr:.2f}s  ({dur:.2f}s)"
            col = seg.color if (self._playing or self._orig_playing) else (70, 70, 70)
            screen.blit(font_md.render(info, True, col), (info_x, hud_y + 10))

        if self._segmenting:
            _SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
            spin_ch = _SPIN[int(time.monotonic() * 8) % len(_SPIN)]
            stxt = font_sm.render(f"{spin_ch}  segmenting…", True, (180, 140, 60))
            screen.blit(stxt, (info_x, hud_y + 36))

        if self._locked_seg is not None and self._mode in ("granular", "palette"):
            lock_hint = font_sm.render("locked — click to unlock", True, (160, 100, 220))
            screen.blit(lock_hint, (info_x, hud_y + 50))
        else:
            if self._mode == "palette" and getattr(self, "_pre_palette_mode", "granular") == "original":
                hint = "playing track  ·  SPACE pause  ·  ESC quit"
            elif self._synth_mode == "jigsaw":
                hint = "hover to play  ·  click to lock  ·  SPACE pause"
            else:
                hint = f"hover to play {self._synth_mode}  ·  click to lock  ·  SPACE pause"
            screen.blit(font_sm.render(hint, True, (42, 44, 54)), (info_x, hud_y + 50))

        # ── Buttons ──
        _draw_palette_toggle_btn(screen, btn_palette, self.segments,
                                 is_active=(self._mode == "palette"),
                                 hovered=btn_palette.collidepoint(mp))

        is_orig = (self._mode == "original" or
                   (self._mode == "palette" and getattr(self, "_pre_palette_mode", "granular") == "original"))
        is_paused  = not (self._orig_playing if is_orig else self._playing)
        stop_label = "▶ play" if is_paused else "■ stop"
        stop_col   = _PALETTE[6] if is_paused else _PALETTE[4]   # gold / magenta
        _draw_btn(screen, btn_stop, stop_label, font_sm, stop_col, btn_stop.collidepoint(mp))

        orig_active = is_orig
        orig_col    = _PALETTE[3] if orig_active else (130, 130, 140)   # amber
        _draw_btn(screen, btn_orig,
                  "◉ original" if orig_active else "○ original",
                  font_sm, orig_col, btn_orig.collidepoint(mp), active=orig_active)

        melody_dim = (self._mode == "original")

        # Dropdowns drawn last so they layer over everything when open
        _draw_dropdown(screen, btn_dd, _PEN_OPTIONS, self._pen_sel,
                       self._dd_open, font_sm, mp, label="penalty ")
        if self._synth_mode == "jigsaw":   # chunk only relevant in granular/melody mode
            _draw_dropdown(screen, btn_chunk_dd, list(range(len(_CHUNK_KEYS))),
                           self._chunk_sel, self._chunk_dd_open, font_sm, mp,
                           label="chunk ", display=_CHUNK_DISPLAY)
        if not melody_dim:
            _draw_dropdown(screen, btn_melody, list(range(len(_MELODY_MODES))),
                           self._melody_sel, self._melody_dd_open, font_sm, mp,
                           display=_MELODY_DISPLAY, colors=_MELODY_COLORS)
