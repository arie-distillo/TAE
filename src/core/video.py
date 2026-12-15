"""
core/video.py – Video telemetry extraction and adaptive frame sampling.

The critical difference between still images and drone video
-----------------------------------------------------------
Still images  : XMP metadata embedded in every JPEG → _extract_dji_data() works.
Video frames  : ffmpeg-extracted JPEGs carry NO XMP metadata.
                Telemetry must come from either:
                  (a) the DJI .SRT sidecar file the drone generates alongside
                      every .MP4  (preferred — always try this first), or
                  (b) the binary 'djmd' data stream embedded directly in the
                      .MP4 container (parsed via exiftool -ee).

This module provides:
  SRTFrame               – telemetry dataclass shared by all telemetry sources
  SRTParser              – parse 3 DJI SRT format variants into SRTFrame records
  EmbeddedTelemetryParser– extract telemetry from the djmd stream via exiftool
  AdaptiveSampler        – compute the optimal frame sampling interval
  VideoSampler           – extract JPEG frames paired with interpolated telemetry
"""

import json
import logging
import math
import re
import subprocess
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

logger = logging.getLogger("TAE.Video")


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SRTFrame:
    """Telemetry for one subtitle block (≈ one video frame at recording FPS)."""
    frame_idx:    int
    timestamp_ms: int    # milliseconds from start of video
    lat:          float
    lon:          float
    alt_m:        float  # AGL altitude (RelativeAltitude equivalent)
    gimbal_pitch: float  # degrees; -90 = nadir
    gimbal_yaw:   float  # degrees clockwise from North
    gimbal_roll:  float  # degrees
    flight_yaw:   float  = 0.0  # drone body heading (DroneYaw / flightYaw in spatial.py)


# ─────────────────────────────────────────────────────────────────────────────
# SRT parser — handles 3 DJI format families
# ─────────────────────────────────────────────────────────────────────────────
#
# Format A  (Mini 2, Air 2, Mavic Air 2 — no gimbal fields):
#   [latitude: 31.235678] [longitude: 34.567890] [altitude: 98.34]
#
# Format B  (Air 2S, Mavic 3, newer firmware — includes gimbal):
#   [latitude : 31.235678] [longitude : 34.567890] [altitude : 98.34]
#   [gb_yaw : 12.4] [gb_pitch : -89.8] [gb_roll : 0.0]
#
# Format C  (FPV / Avata):
#   GPS (31.235678, 34.567890, 0), D 0.00m, H 98.34m, H.S 0.0m/s, V.S 0.00m/s

_TC_RE      = re.compile(r'(\d{2}):(\d{2}):(\d{2})[,.](\d{3})')
_GPS_FPV_RE = re.compile(r'GPS\s*\(([+-]?\d+\.\d+),\s*([+-]?\d+\.\d+)', re.I)
_LAT_RE     = re.compile(r'\[latitude\s*:\s*([+-]?\d+\.?\d*)', re.I)
_LON_RE     = re.compile(r'\[longitude\s*:\s*([+-]?\d+\.?\d*)', re.I)
_ALT_RE     = re.compile(r'\[altitude\s*:\s*([+-]?\d+\.?\d*)', re.I)
_H_AGL_RE   = re.compile(r'(?:^|[,\s])H\s+([+-]?\d+\.?\d*)m')   # FPV: "H 98.34m"
_PITCH_RE   = re.compile(r'\[gb_pitch\s*:\s*([+-]?\d+\.?\d*)', re.I)
_YAW_RE     = re.compile(r'\[gb_yaw\s*:\s*([+-]?\d+\.?\d*)', re.I)
_ROLL_RE    = re.compile(r'\[gb_roll\s*:\s*([+-]?\d+\.?\d*)', re.I)


def _tc_to_ms(h: str, m: str, s: str, ms: str) -> int:
    return (int(h) * 3600 + int(m) * 60 + int(s)) * 1000 + int(ms)


def _parse_block(content: str, frame_idx: int, start_ms: int) -> "SRTFrame | None":
    """Parse the text body of one SRT block. Returns None if no GPS found."""
    # Strip font tags (present in most DJI formats)
    text = re.sub(r'<[^>]+>', '', content)

    lat = lon = alt = None

    # ── Format C: FPV GPS(lat,lon,alt_abs) ───────────────────────────────────
    m = _GPS_FPV_RE.search(text)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        h_m = _H_AGL_RE.search(text)
        alt = float(h_m.group(1)) if h_m else 0.0
    else:
        # ── Formats A / B ─────────────────────────────────────────────────────
        lat_m = _LAT_RE.search(text)
        lon_m = _LON_RE.search(text)
        alt_m = _ALT_RE.search(text)
        if lat_m and lon_m:
            lat = float(lat_m.group(1))
            lon = float(lon_m.group(1))
            alt = float(alt_m.group(1)) if alt_m else 0.0

    if lat is None or lon is None:
        return None

    pitch_m      = _PITCH_RE.search(text)
    yaw_m        = _YAW_RE.search(text)
    roll_m       = _ROLL_RE.search(text)
    absolute_yaw = float(yaw_m.group(1)) if yaw_m else 0.0

    return SRTFrame(
        frame_idx    = frame_idx,
        timestamp_ms = start_ms,
        lat          = lat,
        lon          = lon,
        alt_m        = alt or 0.0,
        gimbal_pitch = float(pitch_m.group(1)) if pitch_m else -90.0,
        gimbal_yaw   = absolute_yaw,
        gimbal_roll  = float(roll_m.group(1))  if roll_m  else 0.0,
    )


class SRTParser:
    """Parse DJI .SRT sidecar files and convert frames to pose_metadata format."""

    # ── Parsing ───────────────────────────────────────────────────────────────

    def parse(self, srt_path: Path) -> list[SRTFrame]:
        """
        Parse a DJI SRT file into a list of SRTFrame records (one per block).
        Blocks with no GPS data are silently skipped.
        """
        text   = srt_path.read_text(encoding="utf-8", errors="ignore")
        blocks = re.split(r"\n\s*\n", text.strip())

        frames: list[SRTFrame] = []
        for block in blocks:
            lines = block.strip().splitlines()
            if len(lines) < 3:
                continue
            # Line 0: subtitle index
            try:
                idx = int(lines[0].strip()) - 1
            except ValueError:
                continue
            # Line 1: timecode  "HH:MM:SS,mmm --> HH:MM:SS,mmm"
            tc_m = _TC_RE.search(lines[1])
            if not tc_m:
                continue
            start_ms = _tc_to_ms(*tc_m.groups()[:4])
            content  = "\n".join(lines[2:])
            frame    = _parse_block(content, idx, start_ms)
            if frame:
                frames.append(frame)

        logger.info(
            f"SRT '{srt_path.name}': {len(frames)} telemetry frames "
            f"({len(blocks)} blocks)"
        )
        return frames

    # ── Interpolation ─────────────────────────────────────────────────────────

    def interpolate(
        self, frames: list[SRTFrame], timestamp_ms: int
    ) -> "SRTFrame | None":
        """
        Return the SRTFrame whose timestamp is closest to timestamp_ms,
        with linear interpolation of position/angles between neighbouring frames.
        """
        if not frames:
            return None
        if len(frames) == 1 or timestamp_ms <= frames[0].timestamp_ms:
            return frames[0]
        if timestamp_ms >= frames[-1].timestamp_ms:
            return frames[-1]

        # Binary search
        lo, hi = 0, len(frames) - 1
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if frames[mid].timestamp_ms <= timestamp_ms:
                lo = mid
            else:
                hi = mid

        f0, f1 = frames[lo], frames[hi]
        dt = f1.timestamp_ms - f0.timestamp_ms
        t  = (timestamp_ms - f0.timestamp_ms) / dt if dt else 0.0
        t  = max(0.0, min(1.0, t))

        def lerp(a: float, b: float) -> float:
            return a + (b - a) * t

        return SRTFrame(
            frame_idx    = f0.frame_idx,
            timestamp_ms = timestamp_ms,
            lat          = lerp(f0.lat,          f1.lat),
            lon          = lerp(f0.lon,           f1.lon),
            alt_m        = lerp(f0.alt_m,         f1.alt_m),
            gimbal_pitch = lerp(f0.gimbal_pitch,  f1.gimbal_pitch),
            gimbal_yaw   = lerp(f0.gimbal_yaw,    f1.gimbal_yaw),
            gimbal_roll  = lerp(f0.gimbal_roll,   f1.gimbal_roll),
            flight_yaw   = lerp(f0.flight_yaw,    f1.flight_yaw),
        )

    # ── Conversion to pose_metadata format ───────────────────────────────────

    def to_meta_entry(
        self, srt_frame: SRTFrame, jpeg_path: Path, img_w: int, img_h: int
    ) -> dict:
        """
        Convert an SRTFrame to the pose_metadata.json entry format consumed by
        the ingestion pipeline (same structure as _extract_dji_data() output).
        """
        return {
            "full_path":    str(jpeg_path),
            "lat":          srt_frame.lat,
            "lon":          srt_frame.lon,
            "z":            srt_frame.alt_m,
            "gimbal_pitch": srt_frame.gimbal_pitch,
            "gimbal_yaw":   srt_frame.gimbal_yaw,
            "gimbal_roll":  srt_frame.gimbal_roll,
            "flight_yaw":   srt_frame.flight_yaw,
            "img_w_px":     img_w,
            "img_h_px":     img_h,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Embedded telemetry parser  (via exiftool -ee)
# ─────────────────────────────────────────────────────────────────────────────

def _exif_float(rec: dict, *keys: str) -> "float | None":
    """
    Try each tag name in *keys* against the exiftool JSON record and return
    the first value that can be coerced to float, or None if none succeed.
    """
    for key in keys:
        v = rec.get(key)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return None


class EmbeddedTelemetryParser:
    """
    Extract DJI flight telemetry from the proprietary 'djmd' binary data stream
    embedded in .MP4 files produced by DJI drones (Mavic 3, Air 3, Mini 4 Pro, …).

    Why exiftool?
    -------------
    The djmd stream is protobuf-encoded with an unpublished schema.  ExifTool's
    DJI module has reverse-engineered this format and is the only reliable public
    decoder.  Home-rolled protobuf parsers are brittle because field IDs, scaling
    factors, and coordinate encoding differ across firmware versions.

    Usage priority
    --------------
    Always prefer an .SRT sidecar when one is available — it is a plain-text
    format that is trivially parseable and guaranteed to be complete.  Use this
    class as a fallback when the video has been transferred without its sidecar.

    Falls back gracefully (returns []) when:
      • exiftool is not installed
      • the file has no embedded telemetry track
      • exiftool cannot decode the stream (rare firmware variant)
    """

    # Tag names exiftool uses for DJI embedded-stream samples.
    # Multiple candidates handle the variation across drone models / exiftool versions.
    _LAT_KEYS        = ("GPSLatitude",)
    _LON_KEYS        = ("GPSLongitude",)
    _ALT_KEYS        = ("RelativeAltitude", "AbsoluteAltitude", "GPSAltitude")
    _PITCH_KEYS      = ("GimbalPitch",)
    _YAW_KEYS        = ("GimbalYaw",)
    _ROLL_KEYS       = ("GimbalRoll",)
    _FLIGHT_YAW_KEYS = ("DroneYaw",)   # drone body heading → flightYaw in spatial.py
    _TIME_KEYS       = ("SampleTime",)

    # ── Availability check ────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if exiftool is installed and callable."""
        try:
            subprocess.run(
                ["exiftool", "-ver"],
                capture_output=True,
                timeout=5,
            )
            return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    # ── Main parse entry point ────────────────────────────────────────────────

    def parse(self, video_path: Path) -> list[SRTFrame]:
        """
        Shell out to ``exiftool -ee -j -n`` and convert per-sample records to
        SRTFrame objects.

        exiftool -ee (ExtractEmbedded) reads the binary djmd track and emits
        one JSON object per telemetry sample (≈ one per source video frame).
        The -n flag returns numeric values without unit strings so floats parse
        cleanly.  Records without a GPSLatitude/GPSLongitude pair are skipped
        (the first record in the array is always the top-level file metadata).

        Parameters
        ----------
        video_path : Path to the .MP4 (or other DJI video container).

        Returns
        -------
        list[SRTFrame] — one entry per telemetry sample, sorted by timestamp.
        Empty list on any failure.
        """
        cmd = ["exiftool", "-ee", "-j", "-n", str(video_path)]

        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,   # large 4K files at high bitrate can be slow
            )
        except FileNotFoundError:
            logger.warning(
                "exiftool not found — install it to parse embedded DJI telemetry. "
                "Debian/Ubuntu: sudo apt-get install libimage-exiftool-perl"
            )
            return []
        except subprocess.TimeoutExpired:
            logger.warning(
                f"exiftool timed out after 120 s on '{video_path.name}'"
            )
            return []

        if res.returncode != 0:
            logger.warning(
                f"exiftool exited {res.returncode} for '{video_path.name}': "
                f"{res.stderr.strip()[:200]}"
            )
            return []

        try:
            records: list[dict] = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            logger.warning(
                f"exiftool produced malformed JSON for '{video_path.name}': {exc}"
            )
            return []

        frames: list[SRTFrame] = []
        for rec in records:
            lat = _exif_float(rec, *self._LAT_KEYS)
            lon = _exif_float(rec, *self._LON_KEYS)
            if lat is None or lon is None:
                continue    # top-level file record or sample without GPS fix

            timestamp_ms = int(
                (_exif_float(rec, *self._TIME_KEYS) or 0.0) * 1000
            )
            alt_m        = _exif_float(rec, *self._ALT_KEYS)        or 0.0
            gimbal_pitch = _exif_float(rec, *self._PITCH_KEYS)      or -90.0
            gimbal_yaw   = _exif_float(rec, *self._YAW_KEYS)        or 0.0
            gimbal_roll  = _exif_float(rec, *self._ROLL_KEYS)       or 0.0
            flight_yaw   = _exif_float(rec, *self._FLIGHT_YAW_KEYS) or 0.0

            frames.append(SRTFrame(
                frame_idx    = len(frames),
                timestamp_ms = timestamp_ms,
                lat          = lat,
                lon          = lon,
                alt_m        = alt_m,
                gimbal_pitch = gimbal_pitch,
                gimbal_yaw   = gimbal_yaw,
                gimbal_roll  = gimbal_roll,
                flight_yaw   = flight_yaw,
            ))

        if frames:
            logger.info(
                f"Embedded telemetry: {len(frames)} frames from "
                f"'{video_path.name}' (exiftool parsed {len(records)} records)"
            )
        else:
            logger.info(
                f"No embedded telemetry in '{video_path.name}' "
                f"(exiftool returned {len(records)} record(s), none with GPS)"
            )
        return frames


# ─────────────────────────────────────────────────────────────────────────────
# DJI djmd direct protobuf parser  (per-frame; no exiftool required)
# ─────────────────────────────────────────────────────────────────────────────
#
# ExifTool's DJI tag documentation (exiftool.org/TagNames/DJI.html) encodes
# the protobuf field path directly in every tag ID.  For dvtm_wm265e.proto
# (Mavic 3 / M3E) the telemetry fields we need are:
#
#   Tag ID                    Meaning                      Notes
#   ─────────────────────     ─────────────────────────    ──────────────────────
#   dvtm_wm265e_3-1-1         FrameNumber                  varint
#   dvtm_wm265e_3-3-3         DroneInfo sub-message        see DroneInfo below
#   dvtm_wm265e_3-3-4-1       GPSInfo sub-message          see GPSInfo below
#   dvtm_wm265e_3-3-4-2       AbsoluteAltitude             float32, metres
#   dvtm_wm265e_3-3-5-1       RelativeAltitude             float32, metres (AGL)
#   dvtm_wm265e_3-4-3         GimbalInfo sub-message       see GimbalInfo below
#
# Shared sub-message schemas (same across all dvtm_*.proto variants):
#   GPSInfo:    field 2 = latitude  (double/float64, radians)
#               field 3 = longitude (double/float64, radians)
#   DroneInfo:  field 1 = yaw   \
#               field 2 = pitch  |- sint32 zigzag, deci-degrees (÷10 → °)
#               field 3 = roll  /
#   GimbalInfo: field 1 = pitch \
#               field 2 = roll   |- sint32 zigzag, deci-degrees (÷10 → °)
#               field 3 = yaw   /
#
# Angle encoding: protobuf sint32 zigzag is confirmed by the compactness
# argument (negative angles like -45 deci-deg encode as 1-byte varint 89 with
# zigzag, vs. 10-byte 2's-complement varint without it).  ExifTool's output
# of GimbalPitch=-4.5 (frame 1) validates: zigzag(89)=-45 → -4.5°.
#
# GPS encoding: float64 (wire_type=1) in radians, confirmed by the 15-digit
# precision of the exiftool-reported value 32.0382276003513° (which = 0.5592
# rad at double precision).
#
# Timestamp: wm265e has no embedded TimeStamp field (unlike AVATA2's 3-1-2).
# Use pts_time from ffprobe packet metadata instead.

def _proto_read_varint(data: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    while pos < len(data):
        b = data[pos]; pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    return val, pos

def _proto_zigzag(n: int) -> int:
    """Decode protobuf zigzag sint32/sint64 → signed integer."""
    return (n >> 1) ^ -(n & 1)

def _proto_parse(data: bytes) -> dict[int, list]:
    """
    Generic protobuf field parser.
    Returns {field_number: [(wire_type, value), …]} where:
      wire_type 0 → value is int (unsigned varint)
      wire_type 1 → value is float (double)
      wire_type 2 → value is bytes (length-delimited)
      wire_type 5 → value is float (single)
    Unknown wire types terminate parsing for safety.
    """
    fields: dict[int, list] = {}
    i = 0
    n = len(data)
    while i < n:
        try:
            tag, i = _proto_read_varint(data, i)
        except Exception:
            break
        if tag == 0:
            break
        fnum    = tag >> 3
        wtype   = tag & 0x07
        try:
            if wtype == 0:                          # varint
                val, i = _proto_read_varint(data, i)
            elif wtype == 1:                        # 64-bit (double)
                val = struct.unpack_from('<d', data, i)[0]; i += 8
            elif wtype == 2:                        # length-delimited
                ln, i = _proto_read_varint(data, i)
                val = data[i:i + ln];               i += ln
            elif wtype == 5:                        # 32-bit (float)
                val = struct.unpack_from('<f', data, i)[0]; i += 4
            else:
                break                               # unknown → stop
        except (struct.error, IndexError):
            break
        fields.setdefault(fnum, []).append((wtype, val))
    return fields

def _pf_bytes(f: dict, n: int) -> bytes | None:
    for wt, v in f.get(n, []):
        if wt == 2: return v
    return None

def _pf_float(f: dict, n: int) -> float | None:
    for wt, v in f.get(n, []):
        if wt in (1, 5): return float(v)
    return None

def _pf_varint(f: dict, n: int) -> int | None:
    for wt, v in f.get(n, []):
        if wt == 0: return v
    return None


# ── Proto variant detection + altitude recovery ──────────────────────────────

def _extract_proto_variant(handler: str) -> str:
    """Extract DJI protobuf variant (e.g. 'wm265e') from handler_name."""
    m = re.search(r'dvtm_(\w+)', handler, re.IGNORECASE)
    return m.group(1).lower() if m else ""

# Variants known to share the wm265e field layout
_WM265E_COMPAT = {"wm265e", "wm265", "wm265m", "wm267"}

# Valid drone altitude range (metres)
_ALT_MIN, _ALT_MAX = 1.0, 10_000.0


def _try_rescale_altitude(raw_val: float | None) -> float | None:
    """
    If *raw_val* is outside the sane altitude range, try interpreting it
    as millimetres or centimetres (some proto variants store altitude in
    sub-metre units as float32).  Returns metres or None.
    """
    if raw_val is None:
        return None
    if _ALT_MIN < raw_val < _ALT_MAX:
        return raw_val                          # already in metres
    for divisor in (1000.0, 100.0, 10.0):       # mm, cm, dm → m
        scaled = raw_val / divisor
        if _ALT_MIN < scaled < _ALT_MAX:
            return scaled
    return None


def _probe_altitude(raw: bytes) -> tuple[float | None, str]:
    """
    Search a djmd packet for a value that looks like drone altitude.

    Strategy (executed in order, first valid value wins):
      1. Float fields at wm265e positions, with unit rescaling
      2. Varint fields at wm265e positions (÷1000 for mm, ÷100 for cm)
      3. Float/varint scan across nearby sub-messages under [3][N]

    Returns (altitude_m, description) or (None, "").
    """
    root = _proto_parse(raw)
    b3 = _pf_bytes(root, 3)
    if not b3:
        return None, ""
    f3 = _proto_parse(b3)

    # ── Strategy 1+2: try known wm265e positions with rescaling ──────────

    # The attitude/GPS wrapper field number may differ across variants:
    # wm265e uses [3][3], others may use [3][2] or [3][4].
    for wrapper_n in (3, 2, 4):
        bw = _pf_bytes(f3, wrapper_n)
        if not bw:
            continue
        fw = _proto_parse(bw)

        # Try rel_alt positions: [3][N][5][1], [3][N][6][1]
        for sub_n in (5, 6, 4):
            bs = _pf_bytes(fw, sub_n)
            if not bs:
                continue
            fs = _proto_parse(bs)
            for field_n in (1, 2, 3):
                # Float (wire_type 1 or 5)
                v = _try_rescale_altitude(_pf_float(fs, field_n))
                if v is not None:
                    return v, f"float at [3][{wrapper_n}][{sub_n}][{field_n}]"
                # Varint (wire_type 0), try mm/cm/dm
                vi = _pf_varint(fs, field_n)
                if vi is not None and vi > 0:
                    v = _try_rescale_altitude(float(vi))
                    if v is not None:
                        return v, f"varint at [3][{wrapper_n}][{sub_n}][{field_n}]"

        # Try direct float in wrapper: [3][N][2], [3][N][5], etc.
        for field_n in range(1, 10):
            v = _try_rescale_altitude(_pf_float(fw, field_n))
            if v is not None:
                return v, f"float at [3][{wrapper_n}][{field_n}]"

    return None, ""


def _parse_wm265e_packet(raw: bytes) -> dict:
    """
    Parse one dvtm_wm265e protobuf packet (Mavic 3 / M3E djmd stream).

    Returns a dict with keys:
      frame_number, lat, lon, abs_alt, rel_alt,
      gimbal_pitch, gimbal_yaw, gimbal_roll,
      drone_yaw, drone_pitch, drone_roll
    Any field not found in the packet defaults to None.
    """
    out = dict(frame_number=None, lat=None, lon=None,
               abs_alt=None, rel_alt=None,
               gimbal_pitch=None, gimbal_yaw=None, gimbal_roll=None,
               drone_yaw=None, drone_pitch=None, drone_roll=None)

    root = _proto_parse(raw)

    # [3] = per-frame data block
    b3 = _pf_bytes(root, 3)
    if b3 is None:
        return out
    f3 = _proto_parse(b3)

    # FrameNumber: [3][1][1]
    b3_1 = _pf_bytes(f3, 1)
    if b3_1 is not None:
        f3_1 = _proto_parse(b3_1)
        fn = _pf_varint(f3_1, 1)
        if fn is not None:
            out["frame_number"] = fn

    # Attitude + GPS block: [3][3]
    b3_3 = _pf_bytes(f3, 3)
    if b3_3 is not None:
        f3_3 = _proto_parse(b3_3)

        # DroneInfo: [3][3][3] → yaw[1] pitch[2] roll[3]  (sint32 zigzag, deci-deg)
        b_drone = _pf_bytes(f3_3, 3)
        if b_drone is not None:
            di = _proto_parse(b_drone)
            for key, fn in [("drone_yaw", 1), ("drone_pitch", 2), ("drone_roll", 3)]:
                v = _pf_varint(di, fn)
                if v is not None:
                    out[key] = _proto_zigzag(v) / 10.0

        # [3][3][4] = GPS sub-block + AbsoluteAltitude
        b3_3_4 = _pf_bytes(f3_3, 4)
        if b3_3_4 is not None:
            f3_3_4 = _proto_parse(b3_3_4)

            # GPSInfo: [3][3][4][1] → lat[2] lon[3]  (float64, radians)
            b_gps = _pf_bytes(f3_3_4, 1)
            if b_gps is not None:
                gps = _proto_parse(b_gps)
                lat_r = _pf_float(gps, 2)
                lon_r = _pf_float(gps, 3)
                if lat_r is not None:
                    out["lat"] = math.degrees(lat_r)
                if lon_r is not None:
                    out["lon"] = math.degrees(lon_r)

            # AbsoluteAltitude: [3][3][4][2]  (float32, metres)
            out["abs_alt"] = _pf_float(f3_3_4, 2)

        # RelativeAltitude: [3][3][5][1]  (float32, metres AGL)
        b3_3_5 = _pf_bytes(f3_3, 5)
        if b3_3_5 is not None:
            f3_3_5 = _proto_parse(b3_3_5)
            out["rel_alt"] = _pf_float(f3_3_5, 1)

    # GimbalInfo: [3][4][3] → pitch[1] roll[2] yaw[3]  (sint32 zigzag, deci-deg)
    b3_4 = _pf_bytes(f3, 4)
    if b3_4 is not None:
        f3_4 = _proto_parse(b3_4)
        b_gimbal = _pf_bytes(f3_4, 3)
        if b_gimbal is not None:
            gi = _proto_parse(b_gimbal)
            for key, fn in [("gimbal_pitch", 1), ("gimbal_roll", 2), ("gimbal_yaw", 3)]:
                v = _pf_varint(gi, fn)
                if v is not None:
                    out[key] = _proto_zigzag(v) / 10.0

    return out


class DJIProtobufParser:
    """
    Per-frame DJI djmd telemetry extractor.

    Extracts the raw djmd binary stream via ffmpeg, then decodes each
    protobuf packet using the schema published in ExifTool's DJI tag
    documentation.  Produces one SRTFrame per source video frame (≈ 1319
    frames for a 44-second 30fps video), matching the density of an SRT
    sidecar.

    Requires ffprobe + ffmpeg (already present in TAE's environment).
    No exiftool dependency.

    Protocol detection:
      The handler_name tag identifies the proto variant (e.g. dvtm_wm265e).
      For wm265e-compatible variants the parser uses known field paths.
      For unknown variants, GPS is parsed from the shared sub-message
      layout; altitude is recovered via unit-rescaling (mm/cm → m) and
      positional probing across the proto tree.
    """

    # ── Stream discovery ──────────────────────────────────────────────────────

    def _find_djmd_stream(self, video_path: Path) -> tuple[int | None, str]:
        """Return (stream_index, proto_variant) of the djmd track, or (None, '')."""
        cmd = ["ffprobe", "-v", "error", "-show_streams",
               "-of", "json", str(video_path)]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            info = json.loads(res.stdout)
        except Exception as exc:
            logger.warning("DJIProtobufParser: ffprobe streams failed: %s", exc)
            return None, ""

        for s in info.get("streams", []):
            tag     = s.get("codec_tag_string", "").lower()
            handler = s.get("tags", {}).get("handler_name", "").lower()
            if tag == "djmd" or "dji meta" in handler:
                variant = _extract_proto_variant(handler)
                logger.info(
                    "DJIProtobufParser: djmd stream %d | handler='%s' | variant=%s",
                    s["index"], handler, variant or "(unknown)",
                )
                return s["index"], variant
        return None, ""

    # ── Packet extraction ─────────────────────────────────────────────────────

    def _get_packet_meta(
        self, video_path: Path, stream_idx: int
    ) -> list[tuple[float, int]]:
        """
        Return [(pts_seconds, size_bytes), …] for every djmd packet,
        in presentation-time order.
        """
        cmd = ["ffprobe", "-v", "error",
               "-select_streams", str(stream_idx),
               "-show_packets", "-of", "json", str(video_path)]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            pkts = json.loads(res.stdout).get("packets", [])
        except Exception as exc:
            logger.warning("DJIProtobufParser: packet metadata failed: %s", exc)
            return []
        return [
            (float(p.get("pts_time", 0.0)), int(p["size"]))
            for p in pkts
        ]

    def _extract_stream_bytes(
        self, video_path: Path, stream_idx: int
    ) -> bytes:
        """
        Dump the raw djmd payload bytes (all packets concatenated) via ffmpeg.
        Returns b"" on failure.
        """
        cmd = ["ffmpeg", "-v", "error",
               "-i", str(video_path),
               "-map", f"0:{stream_idx}",
               "-c", "copy",
               "-f", "data",
               "pipe:1"]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=120)
            return res.stdout
        except Exception as exc:
            logger.warning("DJIProtobufParser: ffmpeg stream extract failed: %s", exc)
            return b""

    # ── Main entry point ──────────────────────────────────────────────────────

    def parse(self, video_path: Path) -> list[SRTFrame]:
        """
        Extract and decode all djmd telemetry packets from the video.

        Returns one SRTFrame per packet — typically one per source video
        frame (≈ FPS × duration frames total).
        Returns [] if the video has no djmd stream or extraction fails.
        """
        stream_idx, variant = self._find_djmd_stream(video_path)
        if stream_idx is None:
            logger.info(
                "DJIProtobufParser: no djmd stream in '%s'", video_path.name
            )
            return []

        is_wm265e = variant in _WM265E_COMPAT

        pkt_meta = self._get_packet_meta(video_path, stream_idx)
        if not pkt_meta:
            logger.warning(
                "DJIProtobufParser: no packet metadata for '%s'", video_path.name
            )
            return []

        raw_stream = self._extract_stream_bytes(video_path, stream_idx)
        if not raw_stream:
            logger.warning(
                "DJIProtobufParser: empty binary stream for '%s'", video_path.name
            )
            return []

        # Sanity check: total size should match sum of individual packet sizes
        expected = sum(sz for _, sz in pkt_meta)
        if len(raw_stream) != expected:
            logger.warning(
                "DJIProtobufParser: stream size mismatch "
                "(got %d bytes, expected %d) — packet boundaries may be wrong",
                len(raw_stream), expected,
            )

        # Split raw bytes into individual packets and decode each one
        frames: list[SRTFrame] = []
        offset = 0
        n_gps_ok = 0
        _DEFAULT_ALT_M = 80.0          # last-resort fallback
        _alt_probe_result: float | None = None   # cached probe result
        _alt_probe_done = False

        for frame_idx, (pts_s, size) in enumerate(pkt_meta):
            chunk = raw_stream[offset:offset + size]
            offset += size
            if len(chunk) < size:
                logger.debug("DJIProtobufParser: short chunk at frame %d", frame_idx)
                break

            try:
                p = _parse_wm265e_packet(chunk)
            except Exception as exc:
                logger.debug(
                    "DJIProtobufParser: parse error frame %d: %s", frame_idx, exc
                )
                continue

            lat = p["lat"]
            lon = p["lon"]
            if lat is None or lon is None:
                continue    # packet has no GPS fix

            # ── Altitude recovery ────────────────────────────────────────
            raw_alt = p["rel_alt"] or p["abs_alt"] or 0.0

            if is_wm265e:
                # Trusted layout — just clamp obviously bad values
                if raw_alt <= 0:
                    raw_alt = _DEFAULT_ALT_M
            else:
                # Unknown variant — try rescaling, then probe, then default
                rescued = _try_rescale_altitude(raw_alt)
                if rescued is not None:
                    raw_alt = rescued
                elif not _alt_probe_done:
                    # Probe once on this packet to find altitude elsewhere
                    probed, desc = _probe_altitude(chunk)
                    _alt_probe_done = True
                    if probed is not None:
                        _alt_probe_result = probed
                        logger.info(
                            "DJIProtobufParser: altitude probed → %.1fm "
                            "from %s (variant=%s)",
                            probed, desc, variant or "unknown",
                        )
                        raw_alt = probed
                    else:
                        logger.warning(
                            "DJIProtobufParser: altitude probe failed "
                            "(variant=%s) — using %.0fm default",
                            variant or "unknown", _DEFAULT_ALT_M,
                        )
                        raw_alt = _DEFAULT_ALT_M
                elif _alt_probe_result is not None:
                    raw_alt = _alt_probe_result     # reuse cached probe
                else:
                    raw_alt = _DEFAULT_ALT_M

            n_gps_ok += 1
            frames.append(SRTFrame(
                frame_idx    = frame_idx,
                timestamp_ms = int(pts_s * 1000),
                lat          = lat,
                lon          = lon,
                alt_m        = raw_alt,
                gimbal_pitch = p["gimbal_pitch"] if p["gimbal_pitch"] is not None else -90.0,
                gimbal_yaw   = p["gimbal_yaw"]   if p["gimbal_yaw"]   is not None else 0.0,
                gimbal_roll  = p["gimbal_roll"]  if p["gimbal_roll"]  is not None else 0.0,
                flight_yaw   = p["drone_yaw"]    if p["drone_yaw"]    is not None else 0.0,
            ))

        logger.info(
            "DJIProtobufParser: '%s' → %d/%d packets with GPS (%.0f ms span)",
            video_path.name,
            n_gps_ok, len(pkt_meta),
            (frames[-1].timestamp_ms - frames[0].timestamp_ms) if len(frames) > 1 else 0,
        )
        return frames


# ─────────────────────────────────────────────────────────────────────────────
# Adaptive sampler
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveSampler:
    """
    Computes the recommended frame-sampling interval for video ingestion.

    The key insight: the sampling interval should be set so that consecutive
    sampled frames have the desired ground overlap.  This depends on:
      - AGL altitude (determines footprint size)
      - Flight speed (determines how fast the footprint moves)
      - Target overlap %
    """

    # Fallback heuristic when speed is unknown
    _ALT_TABLE = [
        (30,         1.0),   # < 30 m  → 1 s
        (60,         2.0),   # 30–60 m → 2 s
        (120,        3.0),   # 60–120 m→ 3 s
        (float("inf"), 5.0), # > 120 m → 5 s
    ]

    def compute_interval(
        self,
        alt_m:              float,
        speed_ms:           float,
        sensor_w_mm:        float,
        focal_mm:           float,
        target_overlap_pct: float = 60.0,
    ) -> float:
        """
        Return recommended sampling interval in seconds.

        Derivation
        ----------
        footprint_w_m = alt × (sensor_width_mm / focal_length_mm)
        non_overlap_m = (1 − overlap/100) × footprint_w_m
        T             = non_overlap_m / speed_m_s
        """
        if alt_m <= 0 or speed_ms <= 0 or focal_mm <= 0:
            return self.altitude_heuristic(alt_m)
        footprint_w = alt_m * (sensor_w_mm / focal_mm)
        non_overlap = (1.0 - target_overlap_pct / 100.0) * footprint_w
        interval    = non_overlap / speed_ms
        # Clamp to operationally sensible range
        return max(0.5, min(interval, 10.0))

    def altitude_heuristic(self, alt_m: float) -> float:
        """Conservative fallback when speed is unavailable."""
        for threshold, interval in self._ALT_TABLE:
            if alt_m <= threshold:
                return interval
        return 5.0

    def from_srt_frames(
        self,
        srt_frames:         list[SRTFrame],
        sensor_w_mm:        float,
        focal_mm:           float,
        target_overlap_pct: float = 60.0,
    ) -> float:
        """
        Estimate interval from the first few SRT frames.
        Speed is derived from consecutive GPS positions; altitude from frame 0.
        """
        if not srt_frames:
            return 2.0

        alt_m    = srt_frames[0].alt_m if srt_frames[0].alt_m > 1 else 80.0
        speed_ms = 0.0

        # Estimate ground speed from the first two GPS-distinct frames
        for i in range(1, min(15, len(srt_frames))):
            f0, f1 = srt_frames[i - 1], srt_frames[i]
            dt_s   = (f1.timestamp_ms - f0.timestamp_ms) / 1000.0
            if dt_s <= 0:
                continue
            dlat_m = (f1.lat - f0.lat) * 111_320.0
            dlon_m = (
                (f1.lon - f0.lon)
                * 111_320.0
                * math.cos(math.radians((f0.lat + f1.lat) / 2))
            )
            dist_m = math.hypot(dlat_m, dlon_m)
            if dist_m > 0.2:  # at least 20 cm movement between consecutive SRT entries
                speed_ms = dist_m / dt_s
                break

        interval = self.compute_interval(
            alt_m, speed_ms, sensor_w_mm, focal_mm, target_overlap_pct
        )
        logger.info(
            f"Adaptive sampling: alt={alt_m:.0f}m  speed={speed_ms:.1f}m/s  "
            f"→ interval={interval:.1f}s"
        )
        return interval


# ─────────────────────────────────────────────────────────────────────────────
# Video sampler
# ─────────────────────────────────────────────────────────────────────────────

class VideoSampler:
    """
    Extracts JPEG frames from a video at adaptive or fixed intervals,
    pairing each frame with its interpolated SRT telemetry.

    The output is a list of (jpeg_path, SRTFrame | None) pairs that drop
    directly into the existing ingestion pipeline with no further changes —
    SRTFrame is converted to the pose_metadata.json format by SRTParser.to_meta_entry().
    """

    def __init__(
        self,
        sampler: AdaptiveSampler | None = None,
        parser:  SRTParser | None = None,
    ):
        self._sampler = sampler or AdaptiveSampler()
        self._parser  = parser  or SRTParser()

    def sample_file(
        self,
        video_path:         Path,
        out_dir:            Path,
        srt_frames:         list[SRTFrame] | None = None,
        interval_sec:       float = 2.0,
        adaptive:           bool  = True,
        target_overlap_pct: float = 60.0,
        sensor_w_mm:        float = 6.3,
        focal_mm:           float = 4.5,
        jpeg_quality:       int   = 92,
        on_progress:        Callable[[int, int], None] | None = None,
        base_ms:            int   = 0,
        first_ms:           int   = 0,
    ) -> list[tuple[Path, "SRTFrame | None"]]:
        """
        Extract frames at computed intervals and pair with telemetry.

        Parameters
        ----------
        video_path          : source video file
        out_dir             : directory for extracted JPEG frames
        srt_frames          : parsed SRT telemetry (None if no SRT available)
        interval_sec        : fixed interval (used when adaptive=False or no SRT)
        adaptive            : if True, compute interval from SRT altitude + speed
        target_overlap_pct  : target ground overlap between consecutive frames
        sensor_w_mm/focal_mm: camera params for footprint calculation
        on_progress         : callback(frames_done, frames_estimated)
        first_ms            : time of the first sample in this file (ms from its start);
                              a stream passes the phase left over from the previous
                              segment so the cadence runs across segment boundaries

        Returns
        -------
        list of (jpeg_path, SRTFrame | None)
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = video_path.stem

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        src_fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_ms  = int(total_frames / src_fps * 1000)

        # Peek at first frame for image dimensions
        ret, first_frame = cap.read()
        if not ret:
            cap.release()
            raise RuntimeError(f"Cannot read first frame: {video_path}")
        img_h, img_w = first_frame.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Determine sampling interval
        if adaptive and srt_frames:
            interval_sec = self._sampler.from_srt_frames(
                srt_frames, sensor_w_mm, focal_mm, target_overlap_pct
            )
        else:
            logger.info(f"Fixed sampling interval: {interval_sec:.1f}s")

        self.last_interval_sec = interval_sec
        interval_ms      = int(interval_sec * 1000)
        estimated_frames = max(1, duration_ms // interval_ms)

        results:   list[tuple[Path, SRTFrame | None]] = []
        prev_gray: np.ndarray | None = None
        sample_idx = 0
        fi         = 0
        next_ms    = max(0, int(first_ms))

        logger.info(
            f"Sampling '{video_path.name}' | "
            f"duration={duration_ms/1000:.1f}s | "
            f"src_fps={src_fps:.0f} | "
            f"interval={interval_sec:.1f}s | "
            f"~{estimated_frames} frames expected"
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Two clocks. rel_ms drives the sampling cadence (segment-relative,
            # always starts at 0). abs_ms is the position on the FULL-video
            # timeline and is the ONLY thing telemetry may be keyed against —
            # otherwise each segment re-reads telemetry from t=0 and later
            # segments geolocate through the wrong drone pose.
            rel_ms = int(fi / src_fps * 1000)
            abs_ms = base_ms + rel_ms

            if rel_ms >= next_ms:
                # Motion filter: skip frames that are nearly identical to the
                # previous accepted frame (drone hovering / very slow movement).
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None and gray.shape == prev_gray.shape:
                    mean_diff = cv2.absdiff(gray, prev_gray).mean()
                    if mean_diff < 1.5:   # empirically: < 1.5 ≈ < 1% scene change
                        fi      += 1
                        continue
                prev_gray = gray

                # Write JPEG
                fname = out_dir / f"{stem}_s{sample_idx:05d}.jpg"
                cv2.imwrite(
                    str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                )

                # Pair with interpolated telemetry — keyed on the ABSOLUTE
                # video time. interpolate() stamps the returned SRTFrame with
                # abs_ms, so downstream timestamps are monotonic across segments.
                telem: SRTFrame | None = None
                if srt_frames:
                    telem = self._parser.interpolate(srt_frames, abs_ms)

                results.append((fname, telem))
                sample_idx += 1
                next_ms    += interval_ms

                if on_progress:
                    on_progress(sample_idx, estimated_frames)

            fi += 1

        cap.release()
        logger.info(
            f"Extracted {len(results)} frames from '{video_path.name}'"
        )
        return results