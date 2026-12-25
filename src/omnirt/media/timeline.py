"""Render avatar motions and static gaps into a video template."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
import heapq
from itertools import cycle, islice, repeat
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Iterator, Mapping
from uuid import UUID

import numpy as np
from PIL import Image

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

    def timestamp(frame, index):
        if frame.pts is None or frame.time_base is None:
            return index / float(source_fps)
        return float(frame.pts * frame.time_base)

    origin = timestamp(current, 0)

    def remaining():
        for index, frame in enumerate(decoded, start=1):
            yield timestamp(frame, index) - origin, frame

    timed = remaining()
    upcoming = next(timed, None)
    for index in range(start, stop):
        source_time = clip.source_start + max(0, index / fps - clip.start) * clip.playback_rate
        while upcoming and upcoming[0] <= source_time + 1e-8:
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
    source_width, source_height = (frame.height, frame.width) if swap_axes else (frame.width, frame.height)
    pixel_aspect = float(sample_aspect_ratio or 1)
    if pixel_aspect == 1 and width - source_width in (0, 1) and height - source_height in (0, 1):
        # Pad odd dimensions for the encoder without resampling the source.
        fitted_width, fitted_height = source_width, source_height
    else:
        aspect = frame.width * pixel_aspect / frame.height
        if swap_axes:
            aspect = 1 / aspect
        fitted_width = max(1, round(min(width, height * aspect)))
        fitted_height = max(1, round(min(height, width / aspect)))
    scaled_width, scaled_height = (fitted_height, fitted_width) if swap_axes else (fitted_width, fitted_height)
    pixel_format = "rgba" if preserve_alpha else "rgb24"
    same_size = (frame.width, frame.height) == (scaled_width, scaled_height)
    fills_canvas = not turns and (fitted_width, fitted_height) == resolution
    # Untagged YUV defaults to limited-range BT.601 in the output encoder.
    default_colors = frame.colorspace in (0, 2, 5, 6) and frame.color_range != 2
    if same_size and fills_canvas and not preserve_alpha and default_colors:
        # Let the encoder consume matching YUV planes directly, avoiding a YUV -> RGB -> YUV round trip.
        return frame

    reformatter = av.video.reformatter.VideoReformatter()
    scaled = reformatter.reformat(
        frame, format=pixel_format, src_color_range=frame.color_range,
        src_colorspace="ITU709" if frame.colorspace == 1 else "ITU601", dst_colorspace="ITU601",
    )
    if not same_size:
        if preserve_alpha:
            # Pillow resamples premultiplied RGBA so hidden colors do not bleed into visible edges.
            image = Image.fromarray(scaled.to_ndarray())
            resized = image.resize((scaled_width, scaled_height), Image.Resampling.LANCZOS)
            scaled = av.VideoFrame.from_ndarray(np.asarray(resized), format="rgba")
        else:
            scaled = scaled.reformat(width=scaled_width, height=scaled_height, interpolation="LANCZOS")
    if fills_canvas:
        return scaled

    pixels = np.rot90(scaled.to_ndarray(), k=turns)
    image = np.zeros((height, width, pixels.shape[2]), dtype=np.uint8)
    x = (width - fitted_width) // 2
    y = (height - fitted_height) // 2
    image[y:y + fitted_height, x:x + fitted_width] = pixels
    return av.VideoFrame.from_ndarray(image, format=pixel_format)


def _schedule(clips, sequences, static_sources, fallback, duration, fps, audio):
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

    return spans, frame_count


def _samples(av, spans, fps, *, packets=False):
    last = None
    for start, stop, clip, path in spans:
        if path is None:
            yield from repeat(last, stop - start)
            continue
        with av.open(str(path)) as source:
            stream = _video_stream(source, path)
            source_fps = stream.average_rate or stream.guessed_rate or fps
            if packets:
                decoded = (packet for packet in source.demux(stream) if packet.size)
            else:
                decoded = decode_video_frames(av, source, stream)
            with closing(decoded):
                samples = (
                    _gap_frames(decoded, path, source_fps, stop - start, fps)
                    if clip is None
                    else _motion_frames(decoded, path, source_fps, clip, start, stop, fps)
                )
                for sample in samples:
                    last = sample, stream.sample_aspect_ratio
                    yield last


def _copy_intra_frames(av, target, spans, fps, reference):
    """Remux independent frames, including repeated poses, with new timeline timestamps."""
    time_base = Fraction(1, fps)
    with TemporaryDirectory(prefix=".render-", dir=target.parent) as work:
        staged = Path(work) / target.name
        with av.open(str(reference)) as source, av.open(str(staged), "w") as output:
            stream = _video_stream(source, reference)
            video = output.add_stream_from_template(stream, opaque=True)
            video.codec_context.codec_tag = stream.codec_context.codec_tag
            with closing(_samples(av, spans, fps, packets=True)) as samples:
                for index, (original, _) in enumerate(samples):
                    if not original.is_keyframe:
                        raise ValueError("Timeline packet copy requires independent video frames.")
                    packet = av.Packet(bytes(original))
                    packet.stream = video
                    packet.time_base = time_base
                    packet.pts = packet.dts = index
                    packet.duration = 1
                    packet.is_keyframe = True
                    output.mux(packet)
        staged.replace(target)


def render_template(
    directory: Path,
    *,
    clips: Iterable[MotionClip],
    sequences: Mapping[str | UUID, Path],
    static_sources: Iterable[Path] = (),
    fallback: Path | None = None,
    duration: float = 0,
    resolution: tuple[int, int] | None = None,
    fps: int = 25,
    audio: Path | None = None,
) -> tuple[Path, int]:
    """Build a model input in the motion source container, independently of the final export."""
    spans, count = _schedule(clips, sequences, static_sources, fallback, duration, fps, audio)
    paths = list(dict.fromkeys(path for _, _, _, path in spans if path is not None))
    motions = [path for _, _, clip, path in spans if clip is not None]
    candidates = motions + paths
    reference = next((path for path in candidates if path.suffix.lower() == ".mov"), candidates[0])
    vformat = reference.suffix.lower().lstrip(".")
    if vformat not in ("mp4", "mkv", "mov"):
        vformat = "mkv"
    target = directory / f"template.{vformat}"
    with pyav() as av:
        formats = set()
        dimensions = set()
        for path in paths:
            with av.open(str(path)) as source:
                stream = _video_stream(source, path)
                codec = stream.codec_context
                dimensions.add((stream.width, stream.height))
                formats.add((
                    codec.name, codec.codec_tag, stream.pix_fmt, stream.sample_aspect_ratio, codec.extradata,
                    codec.colorspace, codec.color_range, codec.color_primaries, codec.color_trc,
                ))
        compatible = len(dimensions) == 1 and len(formats) == 1
        codec_name, _, pixel_format, *_ = next(iter(formats))
        if compatible and vformat == "mov" and codec_name in {"prores", "mjpeg", "png", "qtrle"}:
            _copy_intra_frames(av, target, spans, fps, reference)
            return target, count

        # Inter-frame video needs decoding for arbitrary cuts. Keep its native YUV planes
        # and use lossless encoding when they can be passed directly to x264.
        if compatible and vformat in {"mov", "mp4"} and pixel_format in {"yuv420p", "yuv422p", "yuv444p"}:
            with closing(_samples(av, spans, fps)) as samples:
                write_video(
                    target, (frame for frame, _ in samples), fps=fps, resolution=next(iter(dimensions)),
                    vformat=vformat, lossless_yuv=pixel_format,
                )
            return target, count

    # A single video stream needs a common canvas for mixed-size assets.
    if len(dimensions) == 1:
        resolution = next(iter(dimensions))
    _render(target, spans, count, reference, resolution, fps, vformat, None, lossless_rgb=True)
    return target, count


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
    lossless_rgb: bool = False,
) -> int:
    """Render through the end of the audio or motions, whichever is longer.

    Set lossless_rgb for MP4 intermediates that will be decoded into RGB by a model.
    """
    static_sources = tuple(static_sources)
    spans, frame_count = _schedule(clips, sequences, static_sources, fallback, duration, fps, audio)
    reference = fallback or (static_sources[0] if static_sources else spans[0][3])
    return _render(
        target, spans, frame_count, reference, resolution, fps,
        vformat or target.suffix.lower().lstrip(".") or "mp4", audio if mux_audio else None, lossless_rgb,
    )


def _render(target, spans, frame_count, reference, resolution, fps, vformat, audio, lossless_rgb):
    with pyav() as av:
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
                    resolution = (width + width % 2, height + height % 2)
                if path in used_paths and (frame_has_alpha(first) or stream.metadata.get("alpha_mode") == "1"):
                    preserve_alpha = True
            if preserve_alpha:
                break

        def frames():
            with closing(_samples(av, spans, fps)) as samples:
                for frame, aspect in samples:
                    yield _fit_canvas(av, frame, resolution, aspect, preserve_alpha=preserve_alpha)

        with closing(frames()) as scheduled:
            return write_video(
                target, scheduled, fps=fps, resolution=resolution,
                vformat=vformat,
                audio=audio, preserve_alpha=preserve_alpha,
                audio_min_duration=Fraction(frame_count, fps), lossless_rgb=lossless_rgb,
            )
