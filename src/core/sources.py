"""
core/sources.py — a mission's stream source.

The stream source is what Start runs: a stream URL (rtsp://, rtmp://, srt://,
http(s)://, udp://, file:...) or a video file path, read as a stream.  A file gets per-frame
positions when it has telemetry: a .srt sidecar with the same name, or a DJI
telemetry track embedded in the video.  A file source is a path that TAE itself
can open (on Railway: a file on its volume).
"""
from __future__ import annotations

import re
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def strip_quotes(text: str) -> str:
    """Trim spaces and one pair of surrounding quotes (Windows "Copy as path" adds them)."""
    text = (text or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def is_url(source: str) -> bool:
    """A source with a scheme (rtsp://, rtmp://, srt://, http(s)://, udp://, file:...).
    A Windows drive letter (C:\\...) is a path, not a scheme."""
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]+:(//|[^\\])", source or ""))


def source_problem(source: str) -> str | None:
    """None when `source` can be run here (a URL, or a video file on this server),
    otherwise why not.  "" (no source yet) is allowed."""
    if not source or is_url(source):
        return None
    f = Path(source)
    if not f.is_file():
        return f"File not found: {source}"
    if f.suffix.lower() not in VIDEO_EXTS:
        return f"Not a video file ({', '.join(sorted(VIDEO_EXTS))}): {source}"
    return None


def is_local_video(source: str) -> bool:
    return bool(source) and not is_url(source) and source_problem(source) is None


def sidecar_of(video: Path) -> Path | None:
    """The .srt next to a video with the same name, if any."""
    for ext in (".srt", ".SRT", ".Srt"):
        c = Path(video).with_suffix(ext)
        if c.is_file():
            return c
    return None
