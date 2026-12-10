"""
core/georef.py - one georeferencing context per mission, backed by drongo.

Every pipeline that needs pixel <-> ground geometry asks the mission's
GeoContext for a drongo FrameGeometry and does no camera maths of its own.
One telemetry track, one camera model and one local ENU frame per mission, so
motion tracks and detections share a coordinate frame.

    ctx = GeoContext.from_video(Path("input/city1-25-40.mov"))
    g = ctx.geometry(t_ms, frame_w, frame_h)      # None outside the telemetry
    g.pixel_to_lat_lon([[u, v]]); g.camera_enu_m; g.rays_world([[u, v]])

Telemetry: drongo's readers (SRT sidecar first, then DJI metadata embedded in
the video). Positions are interpolated between distinct GPS fixes (drongo's
default), so a fix repeated over several frames does not make a staircase.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from drongo import (CameraModel, FrameGeometry, PoseSample, TelemetryPoseProvider,
                    TelemetrySourceKind, TelemetryTrack, open_telemetry)

from config import settings

logger = logging.getLogger("TAE.georef")


def camera_from_settings() -> CameraModel:
    """CAMERA_PRESET if set, else CAMERA_SENSOR_W_MM / CAMERA_FOCAL_MM.
    Only the ratio matters for geometry: it sets the horizontal field of view."""
    preset = getattr(settings, "CAMERA_PRESET", "") or ""
    if preset:
        return CameraModel.preset(preset)
    return CameraModel(settings.CAMERA_SENSOR_W_MM, settings.CAMERA_FOCAL_MM, name="settings")


def camera_from_sidecar(video: Path) -> Optional[CameraModel]:
    """<stem>.camera.json next to the video or one folder up:
    {"sensor_w_mm": .., "focal_mm": ..} (a 35 mm-equivalent pair is fine; only the
    ratio matters). Used for clips whose picture is cropped or from another camera,
    where the configured camera would give the wrong field of view."""
    import json
    for d in (video.parent, video.parent.parent):
        f = d / f"{video.stem}.camera.json"
        if f.is_file():
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
                cam = CameraModel(float(j["sensor_w_mm"]), float(j["focal_mm"]), name=f.name)
                logger.info("Camera from %s: HFOV %.1f deg", f, cam.hfov_deg)
                return cam
            except (OSError, ValueError, KeyError, TypeError) as e:
                logger.warning("Ignoring camera sidecar %s: %s", f, e)
    return None


class GeoContext:
    """Telemetry track + camera + local frame for one mission or stream."""

    def __init__(self, track: TelemetryTrack, camera: Optional[CameraModel] = None,
                 source: str = "") -> None:
        offset = int(getattr(settings, "TELEMETRY_TIME_OFFSET_MS", 0) or 0)
        self.track = track.with_time_offset(offset) if offset else track
        self.camera = camera or camera_from_settings()
        self.provider = TelemetryPoseProvider(self.track, self.camera)
        self.frame = self.provider.frame
        self.source = source
        self._geometry = lru_cache(maxsize=64)(self._geometry_uncached)

    # ---- construction
    @classmethod
    def from_video(cls, video: Path, sidecar: Optional[Path] = None,
                   camera: Optional[CameraModel] = None) -> Optional["GeoContext"]:
        diagnostics: list[str] = []
        track = open_telemetry(Path(video), sidecar, diagnostics=diagnostics)
        if track is None or not len(track):
            logger.warning("No telemetry for %s:\n%s", Path(video).name, "\n".join(diagnostics))
            return None
        if camera is None:
            camera = camera_from_sidecar(Path(video))
        ctx = cls(track, camera, source=f"{track.source.value} ({Path(video).name})")
        logger.info("GeoContext: %d samples from %s, camera %s (HFOV %.1f deg)",
                    len(track), ctx.source, ctx.camera.name, ctx.camera.hfov_deg)
        for note in getattr(track, "notes", []) or []:
            logger.warning("Telemetry note: %s", note)
        return ctx

    @classmethod
    def fixed_anchor(cls, lat: float, lon: float, alt_m: float,
                     camera: Optional[CameraModel] = None) -> "GeoContext":
        """A constant, assumed pose (no telemetry). Camera motion is unknown, so
        anything that needs it (the world-fixed test) must not trust it."""
        p = PoseSample(0, lat, lon, alt_m, 0.0, -90.0, source=TelemetrySourceKind.MANUAL)
        return cls(TelemetryTrack([p]), camera, source="fixed anchor")

    # ---- queries
    @property
    def pose_is_measured(self) -> bool:
        return self.track.source != TelemetrySourceKind.MANUAL

    def geometry(self, t_ms: float, img_w_px: int, img_h_px: int) -> Optional[FrameGeometry]:
        """Geometry of the frame shown at video time t_ms, for an image of the
        given size (intrinsics follow the size). None outside the telemetry."""
        return self._geometry(int(round(t_ms)), int(img_w_px), int(img_h_px))

    def _geometry_uncached(self, t_ms: int, w: int, h: int) -> Optional[FrameGeometry]:
        if not self.pose_is_measured:
            p = self.track[0].with_(t_ms=t_ms)
            return FrameGeometry.from_pose(p, self.camera, w, h, self.frame)
        return self.provider.geometry(t_ms, w, h)


def srt_frames_from_video(video: Path, sidecar: Optional[Path] = None, step_ms: int = 0):
    """TAE SRTFrame list from drongo's telemetry readers (SRT sidecar first, then
    embedded), for the frame-sampling and object-detection paths. drongo decodes
    the gimbal angles of current DJI models (M3E) that TAE's own protobuf parser
    gets wrong. step_ms > 0 resamples the track (GPS-hold collapsed, interpolated)
    at that interval; 0 keeps the recorded samples. None without telemetry."""
    from core.video import SRTFrame
    ctx = GeoContext.from_video(Path(video), sidecar)
    if ctx is None or not ctx.pose_is_measured:
        return None
    track = ctx.track
    if step_ms > 0:
        t0, t1 = track.span_ms
        poses = [track.at(t) for t in range(int(t0), int(t1) + 1, int(step_ms))]
    else:
        poses = list(track)
    out = []
    for i, p in enumerate(q for q in poses if q is not None):
        out.append(SRTFrame(
            frame_idx=i, timestamp_ms=int(p.t_ms), lat=p.lat_deg, lon=p.lon_deg, alt_m=p.alt_agl_m,
            gimbal_pitch=p.gimbal_pitch_deg, gimbal_yaw=p.gimbal_yaw_deg, gimbal_roll=p.gimbal_roll_deg,
            flight_yaw=p.body_yaw_deg if p.body_yaw_deg is not None else p.gimbal_yaw_deg))
    return out or None
