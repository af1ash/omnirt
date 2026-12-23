"""Adapt a rendered timeline and mixed audio to the LatentSync model inputs."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from omnirt.media.audio import write_driving_wav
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
    vformat: str = "mp4",
) -> tuple[Path, Path]:
    driving_audio = directory / "driving.wav"
    audio_samples = write_driving_wav(audio, driving_audio, sample_rate=MODEL_SAMPLE_RATE)

    template = directory / f"template.{vformat}"
    frame_count = render_timeline(
        template,
        clips=clips,
        sequences=sequences,
        static_sources=(sequences[identifier] for identifier in static_ids),
        fallback=avatar,
        duration=duration,
        resolution=resolution,
        fps=MODEL_FPS,
        vformat=vformat,
        audio=driving_audio,
        mux_audio=False,
    )
    aligned_samples = frame_count * MODEL_SAMPLE_RATE // MODEL_FPS
    if aligned_samples > audio_samples:
        padded = directory / "driving-padded.wav"
        write_driving_wav(driving_audio, padded, sample_rate=MODEL_SAMPLE_RATE, sample_count=aligned_samples)
        padded.replace(driving_audio)
    return template, driving_audio
