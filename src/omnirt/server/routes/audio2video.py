"""LiveTalk-compatible LatentSync video creation and download."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from queue import Empty
import sqlite3
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, Json, TypeAdapter, field_validator

from omnirt.api import describe_model, validate
from omnirt.core.types import BackendUnavailableError, DependencyUnavailableError, GenerateRequest, is_generate_result_like
from omnirt.dispatch import TERMINAL_JOB_STATES
from omnirt.media._av import MediaError
from omnirt.media.timeline import MotionClip
from omnirt.media.video import VIDEO_FORMATS
from omnirt.models.latentsync.livetalk_catalog import load_livetalk_assets
from omnirt.models.latentsync.media import prepare_media
from omnirt.server.request_config import model_tier_allowed

router = APIRouter(tags=["audio2video"])
logger = logging.getLogger(__name__)
Number = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
PositiveNumber = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
VideoFPS = Literal[24, 25, 30, 50]
VideoFormat = Literal["mp4", "mkv", "mov"]


class _Resolution(BaseModel):
    width: Annotated[int, Field(strict=True, gt=0, multiple_of=2)]
    height: Annotated[int, Field(strict=True, gt=0, multiple_of=2)]


class _ClipSource(BaseModel):
    id: UUID


class _VideoClip(BaseModel):
    kind: Literal["video"]
    source: _ClipSource
    start: Number
    duration: PositiveNumber
    track: Annotated[int, Field(strict=True, ge=0)] = 0
    source_start: Number = 0
    source_end: Number | None = None
    playback_rate: PositiveNumber = 1

    def to_motion(self) -> MotionClip:
        end = self.source_end
        if end is None:
            end = self.source_start + self.duration * self.playback_rate
        if end <= self.source_start:
            raise ValueError("A video clip's source_end must be greater than source_start.")
        return MotionClip(
            self.source.id, self.track, self.start, self.duration, self.source_start, end, self.playback_rate,
        )


class _AudioClip(BaseModel):
    kind: Literal["audio"]


class _Timeline(BaseModel):
    version: Literal[1]
    time_unit: Literal["seconds"] = "seconds"
    resolution: _Resolution | None = None
    fps: VideoFPS | None = None
    duration: Number = 0
    clips: list[Annotated[_VideoClip | _AudioClip, Field(discriminator="kind")]]


class _ScriptMotion(BaseModel):
    id: UUID
    startTime: Number
    duration: PositiveNumber
    scale_duration: PositiveNumber | None = None

    def to_motion(self) -> MotionClip:
        duration = self.scale_duration if self.scale_duration is not None else self.duration
        return MotionClip(self.id, 0, self.startTime, duration, 0, self.duration, self.duration / duration)


class LiveTalkVideoCreate(BaseModel):
    avatar_id: UUID
    audio_id: UUID
    model_name: Literal["latentsync"] = "latentsync"
    vformat: VideoFormat = "mp4"
    fps: VideoFPS | None = None
    timeline: _Timeline | Json[_Timeline] | None = None
    vscript: str | None = None

    @field_validator("timeline", mode="before")
    @classmethod
    def empty_timeline(cls, value):
        return None if value == "" else value


def _video_dir() -> Path:
    return Path(os.environ.get("OMNIRT_LATENTSYNC_VIDEO_OUTPUT_DIR") or "outputs/latentsync-compat").expanduser().resolve()


def _motion_clips(payload: LiveTalkVideoCreate) -> list[MotionClip]:
    if payload.timeline is not None:
        return [clip.to_motion() for clip in payload.timeline.clips if isinstance(clip, _VideoClip)]
    script = TypeAdapter(list[_ScriptMotion]).validate_json(payload.vscript) if payload.vscript else []
    return [clip.to_motion() for clip in script]


def _wait_for_video(engine, generation, spec):
    submitted = engine.submit(generation, model_spec=spec)
    events = engine.store.subscribe(submitted.id)
    try:
        while True:
            job = engine.get_job(submitted.id)
            if job is None or job.state in TERMINAL_JOB_STATES:
                break
            try:
                events.get(timeout=1)
            except Empty:
                continue
    finally:
        engine.store.unsubscribe(submitted.id, events)
    if job is None or job.state != "succeeded" or not is_generate_result_like(job.result):
        logger.error("LatentSync job %s failed: %s", submitted.id, job.error if job else "job missing")
        raise HTTPException(500, detail="LatentSync video generation failed.")
    return job.result


@router.post("/v1/audio2video/latentsync")
def create_latentsync_video(payload: LiveTalkVideoCreate, request: Request):
    state = request.app.state
    spec = describe_model(payload.model_name, task="audio2video")
    if not model_tier_allowed(spec, state):
        raise HTTPException(403, detail="LatentSync is not enabled for this server tier policy.")

    timeline = payload.timeline
    resolution = (timeline.resolution.width, timeline.resolution.height) if timeline and timeline.resolution else None
    fps = payload.fps or (timeline.fps if timeline else None) or 25
    try:
        clips = _motion_clips(payload)
        assets = load_livetalk_assets(payload.avatar_id, payload.audio_id, {clip.sequence_id for clip in clips})
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except (OSError, sqlite3.Error) as exc:
        logger.warning("LiveTalk media catalog is unavailable: %s", exc)
        raise HTTPException(503, detail="Set OMNIRT_LIVETALK_SQLITE_PATH and OMNIRT_LIVETALK_MEDIA_ROOT to readable LiveTalk data.") from exc

    with TemporaryDirectory(prefix="omnirt-latentsync-") as work_dir:
        try:
            video, audio = prepare_media(
                Path(work_dir), avatar=assets.avatar, audio=assets.audio,
                sequences=assets.sequences, static_ids=assets.static_ids, clips=clips,
                duration=timeline.duration if timeline else 0, resolution=resolution, vformat=payload.vformat,
            )
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        except MediaError as exc:
            logger.warning("LatentSync input preparation failed: %s", exc)
            raise HTTPException(422, detail="Unable to decode or compose the LiveTalk media.") from exc
        except DependencyUnavailableError as exc:
            raise HTTPException(503, detail=str(exc)) from exc

        config = dict(state.default_request_config)
        config.update(output_dir=str(_video_dir()), fps=fps, vformat=payload.vformat)
        generation = GenerateRequest(
            task="audio2video", model=payload.model_name,
            backend=spec.default_backend if state.default_backend == "auto" else state.default_backend,
            inputs={"video": str(video), "audio": str(audio)}, config=config,
        )
        validation = validate(generation, backend=generation.backend)
        if not validation.ok:
            raise HTTPException(400, detail=validation.format_errors())
        try:
            result = _wait_for_video(state.engine, generation, validation.model_spec)
        except BackendUnavailableError as exc:
            raise HTTPException(503, detail=str(exc)) from exc

    artifact = next((item for item in result.outputs if item.kind == "video"), None)
    if artifact is None:
        raise HTTPException(500, detail="LatentSync produced no video artifact.")
    path = Path(artifact.path)
    video_id = UUID(hex=path.stem.removeprefix("latentsync-"))
    duration = artifact.num_frames / fps
    video_file = request.url_for("stream_latentsync_video").path
    return {
        "status": "success",
        "data": {"id": str(video_id), "video_file": f"{video_file}?video_id={video_id}", "duration": duration},
    }


@router.get("/v1/audio2video/latentsync/stream")
def stream_latentsync_video(video_id: UUID):
    root = _video_dir()
    for extension, profile in VIDEO_FORMATS.items():
        path = (root / f"latentsync-{video_id.hex}.{extension}").resolve()
        if path.is_relative_to(root) and path.is_file():
            return FileResponse(path, media_type=profile.mime, filename=f"{video_id}.{extension}")
    raise HTTPException(404, detail="Video not found.")
