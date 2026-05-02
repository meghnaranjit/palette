"""
Segment cache keyed on (resolved path, mtime, penalty).
Stored in ~/.cache/palette/<sha256>.pkl
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

_CACHE_DIR = Path.home() / ".cache" / "palette"


def _key(audio_path: str, pen: float) -> str:
    p = Path(audio_path).resolve()
    mtime = p.stat().st_mtime
    raw = f"{p}|{mtime}|{pen}"
    return hashlib.sha256(raw.encode()).hexdigest()


def load(audio_path: str, pen: float):
    """Return cached segments list or None."""
    cache_file = _CACHE_DIR / f"{_key(audio_path, pen)}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    return None


def save(audio_path: str, pen: float, segments) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _CACHE_DIR / f"{_key(audio_path, pen)}.pkl"
    with open(cache_file, "wb") as f:
        pickle.dump(segments, f)
