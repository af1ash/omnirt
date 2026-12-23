"""Media preparation and output encoding for the LatentSync compatibility API."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import cycle
import json
import math
from pathlib import Path
import subprocess
from uuid import UUID

MODEL_FPS = 25
VIDEO_MIME = {"mp4": "video/mp4", "mkv": "video/x-matroska", "mov": "video/quicktime"}
_VIDEO_ENCODING = {
    "mp4": ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"),
    "mkv": ("-c:v", "ffv1", "-pix_fmt", "yuv420p"),
    "mov": ("-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"),
}


def _run(*command: str) -> str:
    process = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    return process.stdout


def _ffmpeg(*arguments: str) -> None:
    _run("ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *arguments)


def _probe(path: Path, stream: str) -> tuple[dict, dict]:
    metadata = json.loads(_run(
        "ffprobe", "-v", "error", "-select_streams", stream,
        "-show_entries", "stream=duration,width,height:format=duration", "-of", "json", str(path),
    ))
    streams = metadata.get("streams", [])
    if not streams:
        raise ValueError("Media file does not contain the requested audio or video stream.")
    return streams[0], metadata.get("format", {})


def media_duration(path: Path, stream: str) -> float:
    info, container = _probe(path, stream)
    value = info.get("duration")
    if value in (None, "N/A"):
        value = container.get("duration")
    if value in (None, "N/A"):
        raise ValueError("Media duration is unavailable.")
    duration = float(value)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Media duration must be positive and finite.")
    return duration


@dataclass(frozen=True)
class MotionClip:
    sequence_id: UUID
    track: int
    start: float
    duration: float
    source_start: float = 0
    source_end: float | None = None
    playback_rate: float = 1


def _frame_boundary(seconds: float) -> int:
    frame = seconds * MODEL_FPS
    if not math.isfinite(frame):
        raise ValueError("Timeline timestamps must be finite.")
    return math.ceil(frame - 1e-8)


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
    end = max(duration, media_duration(audio, "a:0"), *(clip.start + clip.duration for clip in clips))
    frame_count = max(1, _frame_boundary(end))
    ranges = [(_frame_boundary(clip.start), _frame_boundary(clip.start + clip.duration)) for clip in clips]
    points = sorted({0, frame_count, *(point for pair in ranges for point in pair)})
    fallback = [sequences[identifier] for identifier in static_ids] or [avatar]
    gaps = cycle(fallback)
    spans = []
    for start, stop in zip(points, points[1:]):
        # Higher tracks win. Clips later in the timeline array win on the same track.
        active = (index for index, (first, last) in enumerate(ranges) if first <= start < last)
        winner = max(active, key=lambda index: (clips[index].track, index), default=None)
        if spans and spans[-1][2] == winner:
            spans[-1] = (spans[-1][0], stop, winner)
        else:
            spans.append((start, stop, winner))

    if not resolution:
        reference = avatar or (fallback[0] if static_ids else sequences[clips[0].sequence_id])
        info, _ = _probe(reference, "v:0")
        resolution = (info["width"] // 2 * 2, info["height"] // 2 * 2)
    width, height = resolution
    # Fit the display aspect ratio and keep both dimensions even for yuv420p.
    canvas = (
        f"scale=w='max(2,trunc(min({width},{height}*dar)/2)*2)':"
        f"h='max(2,trunc(min({height},{width}/dar)/2)*2)',"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )

    parts = []
    for index, (start, stop, winner) in enumerate(spans):
        count = stop - start
        part = directory / f"part-{index}.mp4"
        if winner is None:
            source = next(gaps)
            if source is None:
                raise ValueError("Timeline gaps require a static FrameSequence or an avatar source video.")
            options = ("-stream_loop", "-1", "-i", str(source))
            filters = f"fps={MODEL_FPS}"
        else:
            clip = clips[winner]
            source = sequences[clip.sequence_id]
            offset = clip.source_start + max(0, start / MODEL_FPS - clip.start) * clip.playback_rate
            if clip.source_end is not None:
                offset = min(offset, max(clip.source_start, clip.source_end - 1 / MODEL_FPS))
            options = ("-ss", str(offset), "-i", str(source))
            trim = f"trim=duration={clip.source_end - offset}," if clip.source_end is not None else ""
            filters = f"{trim}setpts=(PTS-STARTPTS)/{clip.playback_rate},tpad=stop_mode=clone:stop=-1,fps={MODEL_FPS}"
        _ffmpeg(
            *options, "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", f"{filters},{canvas}",
            "-frames:v", str(count), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(part),
        )
        parts.append(part)
    template = directory / "template.mp4"
    if len(parts) == 1:
        parts[0].replace(template)
    else:
        manifest = directory / "concat.txt"
        manifest.write_text("".join(f"file '{part.name}'\n" for part in parts), encoding="utf-8")
        _ffmpeg("-f", "concat", "-safe", "1", "-i", str(manifest), "-c", "copy", str(template))

    driving_audio = directory / "driving.wav"
    _ffmpeg(
        "-i", str(audio), "-map", "0:a:0", "-af", "apad", "-t", str(frame_count / MODEL_FPS),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(driving_audio),
    )
    return template, driving_audio


def encode_output(source: Path, target: Path, *, fps: int | None, vformat: str) -> None:
    filters = ("-vf", f"fps={fps}") if fps is not None else ()
    _ffmpeg(
        "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?", *filters,
        *_VIDEO_ENCODING[vformat], "-c:a", "aac", str(target),
    )
