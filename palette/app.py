"""
Interactive 2D palette visualizer with real-time granular synthesis.

Controls
--------
Mouse move         : navigate palette, update synthesis
Left-click (wave)  : jump to that frame's palette position + update synthesis
ESC / Q            : quit
SPACE              : freeze cursor (keep current texture playing)
+/-                : adjust k-neighbours for interpolation
"""

from __future__ import annotations

import colorsys
import numpy as np
import pygame
import sounddevice as sd
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA

from .corpus import Corpus
from .engine import GranularEngine

# ------------------------------------------------------------------ constants

_PAD = 50
_BG = (8, 8, 12)
_CROSSHAIR_COL = (210, 210, 210)
_FREEZE_COL = (80, 200, 255)
_FONT_COL = (170, 170, 170)
_WAVE_H = 90      # waveform strip height (top)
_SPEC_H = 100     # spectrum strip height (bottom)


# ------------------------------------------------------------------ helpers

def _timbral_rgb(corpus: Corpus) -> np.ndarray:
    """
    Per-frame RGB from PCA of NMF activations.
    PC0 → hue, PC1 → saturation offset, PC2 → value.
    PCA maximises variance so colours spread across the full palette.
    Returns uint8 array shape (N, 3).
    """
    pca = PCA(n_components=3)
    coords = pca.fit_transform(corpus.activations).astype(np.float32)
    # Normalise each component to [0, 1]
    for i in range(3):
        lo, hi = coords[:, i].min(), coords[:, i].max()
        coords[:, i] = (coords[:, i] - lo) / max(hi - lo, 1e-8)

    h = coords[:, 0]              # full hue range
    s = 0.55 + 0.45 * coords[:, 1]
    v = 0.30 + 0.70 * coords[:, 2]

    rgb = np.array(
        [colorsys.hsv_to_rgb(float(h_), float(s_), float(v_))
         for h_, s_, v_ in zip(h, s, v)],
        dtype=np.float32,
    )
    return (rgb * 255).astype(np.uint8)


def _to_screen(
    embedding: np.ndarray,
    emb_min: np.ndarray,
    emb_max: np.ndarray,
    w: int,
    h: int,
) -> np.ndarray:
    """Embedding coords → screen pixel coords within the palette area, shape (N, 2) int.

    Layout: waveform [0, _WAVE_H), palette [_WAVE_H, h-_SPEC_H), spectrum [h-_SPEC_H, h).
    """
    palette_h = h - _SPEC_H - _WAVE_H
    scale = np.array([w - 2 * _PAD, palette_h - 2 * _PAD], dtype=np.float32)
    norm = (embedding - emb_min) / (emb_max - emb_min + 1e-8)
    screen = (norm * scale + _PAD).astype(int)
    # flip y so low embedding values map to the bottom of the palette area
    screen[:, 1] = (palette_h - _PAD) - screen[:, 1] + _PAD
    # shift down by waveform strip
    screen[:, 1] += _WAVE_H
    return screen


def _from_screen(
    sx: int,
    sy: int,
    emb_min: np.ndarray,
    emb_max: np.ndarray,
    w: int,
    h: int,
) -> np.ndarray:
    palette_h = h - _SPEC_H - _WAVE_H
    sy_local = sy - _WAVE_H     # y relative to top of palette area
    norm = np.array([
        (sx - _PAD) / max(1, w - 2 * _PAD),
        1.0 - (sy_local - _PAD) / max(1, palette_h - 2 * _PAD),
    ])
    return np.clip(norm, 0.0, 1.0) * (emb_max - emb_min) + emb_min


def _build_color_field(
    screen_coords: np.ndarray,
    colors: np.ndarray,
    w: int,
    h: int,
    sigma: float = 22.0,
) -> pygame.Surface:
    """
    Render a smooth color field by accumulating per-frame colors into
    a float image then applying a Gaussian blur.
    Covers the full surface (w × h); palette points land in [_WAVE_H, h-_SPEC_H).
    """
    canvas_h = h - _SPEC_H      # top of spectrum strip
    xs = np.clip(screen_coords[:, 0], 0, w - 1).astype(int)
    ys = np.clip(screen_coords[:, 1], 0, canvas_h - 1).astype(int)

    flat = xs + ys * w
    col_f = colors.astype(np.float32)

    weight = np.bincount(flat, minlength=w * canvas_h).reshape(w, canvas_h).astype(np.float32)
    img = np.stack([
        np.bincount(flat, weights=col_f[:, c], minlength=w * canvas_h)
        .reshape(w, canvas_h).astype(np.float32)
        for c in range(3)
    ], axis=-1)

    for c in range(3):
        img[:, :, c] = gaussian_filter(img[:, :, c], sigma=sigma)
    weight = gaussian_filter(weight, sigma=sigma)

    threshold = weight.max() * 0.008
    mask = weight > threshold
    out = np.zeros((w, canvas_h, 3), dtype=np.uint8)
    for c in range(3):
        channel = np.where(mask, img[:, :, c] / (weight + 1e-8), 0.0)
        out[:, :, c] = np.clip(channel, 0, 255).astype(np.uint8)

    surf = pygame.Surface((w, h))
    surf.fill(_BG)
    px = pygame.surfarray.pixels3d(surf)
    px[:, :canvas_h] = out
    del px

    # Separator: palette bottom / spectrum top
    pygame.draw.line(surf, (30, 30, 35), (0, canvas_h), (w, canvas_h))
    # Separator: waveform bottom / palette top
    pygame.draw.line(surf, (30, 30, 35), (0, _WAVE_H), (w, _WAVE_H))
    return surf


def _build_waveform_surface(
    corpus: Corpus,
    colors: np.ndarray,
    w: int,
) -> pygame.Surface:
    """
    Build the static waveform strip (w × _WAVE_H).

    Each pixel column spans a range of frames. Bar height = normalised RMS;
    bar colour = palette colour of the loudest frame in that column.
    """
    surf = pygame.Surface((w, _WAVE_H))
    surf.fill(_BG)

    n_frames = len(corpus.frame_rms)
    if n_frames == 0:
        return surf

    rms = corpus.frame_rms
    rms_norm = rms / (rms.max() + 1e-8)
    inner_h = _WAVE_H - 6   # 3px border top and bottom

    for px_x in range(w):
        f0 = int(px_x / w * n_frames)
        f1 = max(f0 + 1, int((px_x + 1) / w * n_frames))
        f1 = min(f1, n_frames)

        seg_rms = rms_norm[f0:f1]
        rep_idx = f0 + int(seg_rms.argmax())
        bar_h = int(seg_rms.max() * inner_h)
        col = (int(colors[rep_idx, 0]), int(colors[rep_idx, 1]), int(colors[rep_idx, 2]))

        if bar_h > 0:
            top = 3 + (inner_h - bar_h)
            pygame.draw.line(surf, col, (px_x, top), (px_x, top + bar_h))

    # Song separator lines (vertical)
    if len(corpus.song_frame_offsets) > 1:
        for offset in corpus.song_frame_offsets[1:]:
            sep_x = int(offset / n_frames * w)
            pygame.draw.line(surf, (60, 60, 70), (sep_x, 0), (sep_x, _WAVE_H))

    return surf


def _draw_spectrum(
    surface: pygame.Surface,
    log_spec: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: tuple,
) -> None:
    """Draw a filled spectrum bar in the given rect."""
    n_bins = len(log_spec)
    step = max(1, n_bins // w)
    binned = log_spec[::step][:w]
    if len(binned) == 0:
        return
    mx = binned.max() + 1e-8
    bar_w = max(1, w // len(binned))
    for i, v in enumerate(binned):
        bar_h = int((v / mx) * h)
        rect = pygame.Rect(x + i * bar_w, y + h - bar_h, bar_w, bar_h)
        pygame.draw.rect(surface, color, rect)


# ------------------------------------------------------------------ app

class PaletteApp:
    def __init__(
        self,
        corpus: Corpus,
        width: int = 1280,
        height: int = 900,
        k: int = 8,
        blocksize: int = 512,
    ):
        self.corpus = corpus
        self.W = width
        self.H = height
        self.k = k

        self.emb_min = corpus.embedding.min(0)
        self.emb_max = corpus.embedding.max(0)
        self.screen_coords = _to_screen(
            corpus.embedding, self.emb_min, self.emb_max, width, height
        )
        self.colors = _timbral_rgb(corpus)

        self.engine = GranularEngine(
            fft_size=corpus.fft_size,
            synth_fft_size=2048,
            sr=44100,
            grain_hop=512,
            blocksize=256,
        )

        self._frozen = False
        self._cursor_screen: tuple[int, int] | None = None
        self._neighbor_indices: np.ndarray = np.array([], dtype=int)
        self._hover_label: str = ""
        self._cur_log_spec: np.ndarray | None = None

        # Waveform playhead: global frame index nearest to current palette position
        self._playhead_frame: int | None = None

    def run(self) -> None:
        pygame.init()
        pygame.display.set_caption("Sound Palette")
        screen = pygame.display.set_mode((self.W, self.H))
        font_sm = pygame.font.SysFont("monospace", 12)
        font_md = pygame.font.SysFont("monospace", 14, bold=True)
        self._clock = pygame.time.Clock()

        print("Pre-rendering waveform…")
        wave_surf = _build_waveform_surface(self.corpus, self.colors, self.W)

        print("Pre-rendering color field…")
        scatter_surf = _build_color_field(
            self.screen_coords, self.colors, self.W, self.H
        )

        print("Starting audio engine…")
        self.engine.start()

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        self._frozen = not self._frozen
                    elif event.key == pygame.K_PLUS or event.key == pygame.K_EQUALS:
                        self.k = min(32, self.k + 1)
                    elif event.key == pygame.K_MINUS:
                        self.k = max(1, self.k - 1)

                elif event.type == pygame.MOUSEMOTION and not self._frozen:
                    self._on_mouse_move(event.pos)

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if my < _WAVE_H:
                        self._on_waveform_click(mx)

            # ---- draw ----
            screen.blit(scatter_surf, (0, 0))
            screen.blit(wave_surf, (0, 0))
            self._draw_waveform_overlay(screen)
            self._draw_overlay(screen, font_sm, font_md)
            pygame.display.flip()
            self._clock.tick(60)

        self.engine.stop()
        pygame.quit()

    # ---------------------------------------------------------------- private

    def _on_waveform_click(self, mx: int) -> None:
        """Left-click on waveform: jump palette cursor to that frame's 2D position."""
        n_frames = len(self.corpus.frame_rms)
        if n_frames == 0:
            return
        frame_idx = int(mx / self.W * n_frames)
        frame_idx = max(0, min(frame_idx, n_frames - 1))
        self._playhead_frame = frame_idx

        emb_pt = self.corpus.embedding[frame_idx]

        # Move visible cursor to the screen position of this frame
        sc = _to_screen(
            emb_pt[np.newaxis, :], self.emb_min, self.emb_max, self.W, self.H
        )
        self._cursor_screen = (int(sc[0, 0]), int(sc[0, 1]))

        # Update synthesis to the spectrum at this frame's embedding position
        dists, idxs = self.corpus.query(emb_pt, k=self.k)
        self._neighbor_indices = idxs
        log_spec = self.corpus.interpolated_spectrum(emb_pt, k=self.k)
        self._cur_log_spec = log_spec
        self.engine.set_spectrum(log_spec)

        self._hover_label = self.corpus.song_labels[self.corpus.frame_song_ids[idxs[0]]]

    def _on_mouse_move(self, pos: tuple[int, int]) -> None:
        mx, my = pos
        self._cursor_screen = pos

        # only query if cursor is in the palette canvas
        if not (0 <= mx < self.W and _WAVE_H <= my < self.H - _SPEC_H):
            return

        emb_pt = _from_screen(mx, my, self.emb_min, self.emb_max, self.W, self.H)
        dists, idxs = self.corpus.query(emb_pt, k=self.k)
        self._neighbor_indices = idxs

        # Keep waveform playhead in sync with nearest frame
        self._playhead_frame = int(idxs[0])

        log_spec = self.corpus.interpolated_spectrum(emb_pt, k=self.k)
        self._cur_log_spec = log_spec
        self.engine.set_spectrum(log_spec)

        self._hover_label = self.corpus.song_labels[self.corpus.frame_song_ids[idxs[0]]]

    def _draw_waveform_overlay(self, screen: pygame.Surface) -> None:
        """Draw a vertical playhead line over the waveform strip."""
        if self._playhead_frame is None:
            return
        n_frames = len(self.corpus.frame_rms)
        if n_frames == 0:
            return
        ph_x = int(self._playhead_frame / n_frames * self.W)
        col = _FREEZE_COL if self._frozen else _CROSSHAIR_COL
        pygame.draw.line(screen, col, (ph_x, 0), (ph_x, _WAVE_H - 1), 1)
        # Small triangle at the bottom of the playhead
        tip = (ph_x, _WAVE_H - 1)
        pygame.draw.polygon(screen, col, [tip, (ph_x - 4, _WAVE_H - 8), (ph_x + 4, _WAVE_H - 8)])

    def _draw_overlay(
        self,
        screen: pygame.Surface,
        font_sm: pygame.font.Font,
        font_md: pygame.font.Font,
    ) -> None:
        # spectrum strip background
        spec_y = self.H - _SPEC_H
        pygame.draw.rect(screen, (10, 10, 14), (0, spec_y, self.W, _SPEC_H))

        # spectrum
        if self._cur_log_spec is not None:
            spec_col = _FREEZE_COL if self._frozen else (60, 160, 100)
            _draw_spectrum(
                screen,
                self._cur_log_spec,
                x=_PAD,
                y=spec_y + 10,
                w=self.W - 2 * _PAD,
                h=_SPEC_H - 20,
                color=spec_col,
            )

        # crosshair — only shown when cursor is in the palette region
        if self._cursor_screen:
            mx, my = self._cursor_screen
            if _WAVE_H <= my < self.H - _SPEC_H:
                col = _FREEZE_COL if self._frozen else _CROSSHAIR_COL
                pygame.draw.line(screen, col, (mx - 14, my), (mx + 14, my), 1)
                pygame.draw.line(screen, col, (mx, my - 14), (mx, my + 14), 1)
                pygame.draw.circle(screen, col, (mx, my), 4, 1)

                label = f"{'[frozen]  ' if self._frozen else ''}{self._hover_label}"
                lbl_surf = font_md.render(label, True, col)
                screen.blit(lbl_surf, (mx + 16, my - 9))

        # HUD
        hud_lines = [
            f"k={self.k}   +/- to adjust",
            f"SPACE {'unfreeze' if self._frozen else 'freeze'}",
            "ESC quit",
        ]
        for i, line in enumerate(hud_lines):
            s = font_sm.render(line, True, (60, 60, 65))
            screen.blit(s, (8, self.H - _SPEC_H - 18 - i * 16))

        # fps
        fps_surf = font_sm.render(
            f"{self._clock.get_fps():.0f} fps", True, (50, 50, 55)
        )
        screen.blit(fps_surf, (self.W - 60, 8))
