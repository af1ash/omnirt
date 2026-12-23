"""Render avatar motions and static gaps into a video template."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import heapq
from itertools import cycle, islice
import math
from pathlib import Path
from typing import Iterable, Iterator, Mapping
from uuid import UUID

import numpy as np

from omnirt.media._av import pyav
from omnirt.media.audio import audio_duration
from omnirt.media.video import write_video


@dataclass(frozen=True)
class MotionClip:
    sequence_id: str | UUID
    track: int
    start: float
    duration: float
    source_start: float = 0
    source_end: float | None = None
    playback_rate: float = 1


def frame_boundary(seconds: float, fps: int) -> int:
    frame = seconds * fps
    if not math.isfinite(frame):
        raise ValueError("Timeline timestamps must be finite.")
    return max(0, math.ceil(frame - 1e-8))


def _spans(
    clips: Iterable[MotionClip], fps: int, frame_count: int,
) -> Iterator[tuple[int, int, MotionClip | None]]:
    starts = {}
    boundaries = {0, frame_count}
    for order, clip in enumerate(clips):
        first = frame_boundary(clip.start, fps)
        last = min(frame_count, frame_boundary(clip.start + clip.duration, fps))
        if first < last:
            starts.setdefault(first, []).append((-clip.track, -order, last, clip))
            boundaries.update((first, last))

    active = []
    points = sorted(boundaries)
    begin = 0
    current = None
    for start in points[:-1]:
        for entry in starts.get(start, ()):
            heapq.heappush(active, entry)
        while active and active[0][2] <= start:
            heapq.heappop(active)
        winner = active[0][3] if active else None
        # Hidden clip boundaries must not restart a static gap or motion.
        if winner is not current:
            if start > begin:
                yield begin, start, current
            begin, current = start, winner
    yield begin, frame_count, current


def _video_stream(container, path: Path):
    if not container.streams.video:
        raise ValueError(f"Media has no video stream: {path.name}")
    return container.streams.video[0]


def _motion_frames(source, stream, clip: MotionClip, start: int, stop: int, fps: int):
    decoded = iter(source.decode(stream))
    current = next(decoded, None)
    if current is None:
        raise ValueError(f"Video source has no decoded frames: {Path(source.name).name}")
    origin = current.time or 0
    source_fps = stream.average_rate or stream.guessed_rate or fps

    def remaining():
        for index, frame in enumerate(decoded, start=1):
            timestamp = index / float(source_fps) if frame.time is None else frame.time - origin
            yield timestamp, frame

    timed = remaining()
    upcoming = next(timed, None)
    for index in range(start, stop):
        timestamp = clip.source_start + max(0, index / fps - clip.start) * clip.playback_rate
        while upcoming and upcoming[0] <= timestamp + 1e-8:
            if clip.source_end is not None and upcoming[0] >= clip.source_end - 1e-8:
                break
            current = upcoming[1]
            upcoming = next(timed, None)
        yield current


def _gap_frames(source, stream, count: int, fps: int):
    source_fps = stream.average_rate or stream.guessed_rate or fps
    # LiveTalk's static spans advance from both ends, returning to their first pose.
    peak = int((count - 1) // 2 * source_fps / fps)
    frames = list(islice(source.decode(stream), peak + 1))
    if not frames:
        raise ValueError(f"Video source has no decoded frames: {Path(source.name).name}")
    period = max(1, 2 * (len(frames) - 1))
    for index in range(count):
        distance = min(index, count - 1 - index)
        offset = int(distance * source_fps / fps) % period
        yield frames[min(offset, period - offset)]


def _fit_canvas(av, frame, resolution: tuple[int, int], sample_aspect_ratio):
    width, height = resolution
    turns = frame.rotation // 90 if frame.rotation % 90 == 0 else 0
    swap_axes = turns % 2 != 0
    aspect = frame.width / frame.height * float(sample_aspect_ratio or 1)
    if swap_axes:
        aspect = 1 / aspect
    fitted_width = max(2, int(min(width, height * aspect)) // 2 * 2)
    fitted_height = max(2, int(min(height, width / aspect)) // 2 * 2)
    scaled_width, scaled_height = (fitted_height, fitted_width) if swap_axes else (fitted_width, fitted_height)
    scaled = frame.reformat(width=scaled_width, height=scaled_height, format="rgb24")
    if not turns and (fitted_width, fitted_height) == resolution:
        return scaled

    pixels = np.rot90(scaled.to_ndarray(), k=turns)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - fitted_width) // 2
    y = (height - fitted_height) // 2
    image[y:y + fitted_height, x:x + fitted_width] = pixels
    return av.VideoFrame.from_ndarray(image, format="rgb24")


def render_timeline(
    target: Path,
    *,
    clips: Iterable[MotionClip],
    sequences: Mapping[str | UUID, Path],
    static_sources: Iterable[Path] = (),
    fallback: Path | None = None,
    duration: float = 0,
    resolution: tuple[int, int] | None = None,
    fps: int = 25,
    vformat: str | None = None,
    audio: Path | None = None,
) -> int:
    """Schedule and encode resolved motion assets, returning the number of written frames."""
    if type(fps) is not int or fps < 1:
        raise ValueError("Timeline frame rate must be a positive integer.")
    clips = tuple(clips)
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Timeline duration must be finite and non-negative.")
    for clip in clips:
        fields = (clip.start, clip.duration, clip.source_start, clip.playback_rate)
        if (
            any(not math.isfinite(value) or value < 0 for value in fields)
            or not clip.duration or not clip.playback_rate
            or (clip.source_end is not None and (
                not math.isfinite(clip.source_end) or clip.source_end <= clip.source_start
            ))
        ):
            raise ValueError("Timeline clips require finite positions and positive duration, playback rate and source range.")
        if clip.sequence_id not in sequences:
            raise ValueError(f"Timeline has no source media for {clip.sequence_id}.")
    static = tuple(static_sources) or ((fallback,) if fallback is not None else ())
    end = max(duration, audio_duration(audio) if audio is not None else 0, *(c.start + c.duration for c in clips))
    frame_count = max(1, frame_boundary(end, fps))

    with pyav() as av:
        if resolution is None:
            reference = fallback or (static[0] if static else None)
            if reference is None and clips:
                reference = sequences[clips[0].sequence_id]
            if reference is None:
                raise ValueError("Timeline has no reference video.")
            with av.open(str(reference)) as source:
                stream = _video_stream(source, reference)
                first = next(source.decode(stream), None)
                if first is None:
                    raise ValueError(f"Video source has no decoded frames: {reference.name}")
                width, height = first.width, first.height
                if first.rotation % 180 == 90:
                    width, height = height, width
                resolution = (max(2, width // 2 * 2), max(2, height // 2 * 2))

        def frames():
            gap_sources = cycle(static)
            for start, stop, clip in _spans(clips, fps, frame_count):
                path = next(gap_sources, None) if clip is None else sequences[clip.sequence_id]
                if path is None:
                    raise ValueError(f"Timeline gap at {start / fps:.3f}s requires static or avatar source footage.")
                with av.open(str(path)) as source:
                    stream = _video_stream(source, path)
                    samples = (
                        _gap_frames(source, stream, stop - start, fps)
                        if clip is None
                        else _motion_frames(source, stream, clip, start, stop, fps)
                    )
                    for frame in samples:
                        yield _fit_canvas(av, frame, resolution, stream.sample_aspect_ratio)

        with closing(frames()) as scheduled:
            return write_video(
                target, scheduled, fps=fps, resolution=resolution,
                vformat=vformat or target.suffix.lower().lstrip(".") or "mp4", audio=audio,
            )
