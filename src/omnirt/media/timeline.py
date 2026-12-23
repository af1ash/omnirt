"""Render avatar motions and static gaps into a video template."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
import heapq
from itertools import cycle, islice, repeat
import math
from pathlib import Path
from typing import Iterable, Iterator, Mapping
from uuid import UUID

import numpy as np

from omnirt.media._av import pyav
from omnirt.media.audio import audio_duration
from omnirt.media.video import decode_video_frames, frame_has_alpha, write_video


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


def _motion_frames(decoded, path: Path, source_fps, clip: MotionClip, start: int, stop: int, fps: int):
    current = next(decoded, None)
    if current is None:
        raise ValueError(f"Video source has no decoded frames: {path.name}")
    origin = current.time or 0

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


def _gap_frames(decoded, path: Path, source_fps, count: int, fps: int):
    # LiveTalk's static spans advance from both ends, returning to their first pose.
    peak = int((count - 1) // 2 * source_fps / fps)
    frames = list(islice(decoded, peak + 1))
    if not frames:
        raise ValueError(f"Video source has no decoded frames: {path.name}")
    period = max(1, 2 * (len(frames) - 1))
    for index in range(count):
        distance = min(index, count - 1 - index)
        offset = int(distance * source_fps / fps) % period
        yield frames[min(offset, period - offset)]


def _fit_canvas(av, frame, resolution: tuple[int, int], sample_aspect_ratio, *, preserve_alpha: bool):
    width, height = resolution
    turns = frame.rotation // 90 if frame.rotation % 90 == 0 else 0
    swap_axes = turns % 2 != 0
    aspect = frame.width / frame.height * float(sample_aspect_ratio or 1)
    if swap_axes:
        aspect = 1 / aspect
    fitted_width = max(2, int(min(width, height * aspect)) // 2 * 2)
    fitted_height = max(2, int(min(height, width / aspect)) // 2 * 2)
    scaled_width, scaled_height = (fitted_height, fitted_width) if swap_axes else (fitted_width, fitted_height)
    pixel_format = "rgba" if preserve_alpha else "rgb24"
    scaled = frame.reformat(width=scaled_width, height=scaled_height, format=pixel_format)
    if not turns and (fitted_width, fitted_height) == resolution:
        return scaled

    pixels = np.rot90(scaled.to_ndarray(), k=turns)
    image = np.zeros((height, width, pixels.shape[2]), dtype=np.uint8)
    x = (width - fitted_width) // 2
    y = (height - fitted_height) // 2
    image[y:y + fitted_height, x:x + fitted_width] = pixels
    return av.VideoFrame.from_ndarray(image, format=pixel_format)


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
    mux_audio: bool = True,
) -> int:
    """Render to the longer of the driving audio and the scheduled motions."""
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
    motion_end = max((clip.start + clip.duration for clip in clips), default=0)
    end = max(audio_duration(audio), motion_end) if audio is not None else max(duration, motion_end)
    frame_count = max(1, frame_boundary(end, fps))

    gap_sources = cycle(static)
    spans = []
    for start, stop, clip in _spans(clips, fps, frame_count):
        path = next(gap_sources, None) if clip is None else sequences[clip.sequence_id]
        if path is None and not (audio is not None and spans and stop == frame_count):
            raise ValueError(f"Timeline gap at {start / fps:.3f}s requires static or avatar source footage.")
        spans.append((start, stop, clip, path))

    with pyav() as av:
        reference = fallback or (static[0] if static else spans[0][3])
        used_paths = dict.fromkeys(path for _, _, _, path in spans if path is not None)
        paths_to_probe = dict.fromkeys((reference, *used_paths)) if resolution is None else used_paths
        preserve_alpha = False
        for path in paths_to_probe:
            with av.open(str(path)) as source:
                stream = _video_stream(source, path)
                with closing(decode_video_frames(av, source, stream)) as decoded:
                    first = next(decoded, None)
                if first is None:
                    raise ValueError(f"Video source has no decoded frames: {path.name}")
                if resolution is None:
                    width, height = first.width, first.height
                    if first.rotation % 180 == 90:
                        width, height = height, width
                    resolution = (max(2, width // 2 * 2), max(2, height // 2 * 2))
                if path in used_paths and (frame_has_alpha(first) or stream.metadata.get("alpha_mode") == "1"):
                    preserve_alpha = True
            if preserve_alpha:
                break

        def frames():
            last_frame = None
            for start, stop, clip, path in spans:
                if path is None:
                    # With no static source, hold the last pose over the audio tail.
                    yield from repeat(last_frame, stop - start)
                    continue
                with av.open(str(path)) as source:
                    stream = _video_stream(source, path)
                    source_fps = stream.average_rate or stream.guessed_rate or fps
                    with closing(decode_video_frames(av, source, stream)) as decoded:
                        samples = (
                            _gap_frames(decoded, path, source_fps, stop - start, fps)
                            if clip is None
                            else _motion_frames(decoded, path, source_fps, clip, start, stop, fps)
                        )
                        for frame in samples:
                            last_frame = _fit_canvas(
                                av, frame, resolution, stream.sample_aspect_ratio, preserve_alpha=preserve_alpha,
                            )
                            yield last_frame

        with closing(frames()) as scheduled:
            return write_video(
                target, scheduled, fps=fps, resolution=resolution,
                vformat=vformat or target.suffix.lower().lstrip(".") or "mp4",
                audio=audio if mux_audio else None, preserve_alpha=preserve_alpha,
                audio_min_duration=Fraction(frame_count, fps),
            )
