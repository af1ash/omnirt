"""Adapt a rendered timeline and mixed audio to the LatentSync model inputs."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from omnirt.media.audio import audio_duration, write_driving_wav
from omnirt.media.timeline import MotionClip, render_timeline

MODEL_FPS = 25
MODEL_SAMPLE_RATE = 16000


def prepare_media(
    directory: Path,
    *,
    avatar: Path | None,
    audio: Path,
    sequences: dict[UUID, Path],
    static_ids: list[UUID],
    clips: list[MotionClip],
    duration: float,
    resolution: tuple[int, int] | None,
) -> tuple[Path, Path]:
    template = directory / "template.mp4"
    frame_count = render_timeline(
        template,
        clips=clips,
        sequences=sequences,
        static_sources=(sequences[identifier] for identifier in static_ids),
        fallback=avatar,
        duration=max(duration, audio_duration(audio)),
        resolution=resolution,
        fps=MODEL_FPS,
    )

    driving_audio = directory / "driving.wav"
    write_driving_wav(
        audio, driving_audio, sample_rate=MODEL_SAMPLE_RATE,
        sample_count=frame_count * MODEL_SAMPLE_RATE // MODEL_FPS,
    )
    return template, driving_audio
