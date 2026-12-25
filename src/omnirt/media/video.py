"""Encode and mux CFR video using PyAV."""

from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import chain
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from omnirt.media._av import pyav
from omnirt.media.audio import resample_audio


@dataclass(frozen=True)
class VideoFormat:
    container: str
    codec: str
    pix_fmt: str
    mime: str
    codec_options: dict[str, str] = field(default_factory=dict)
    mux_options: dict[str, str] = field(default_factory=dict)


VIDEO_FORMATS = {
    "mp4": VideoFormat(
        "mp4", "libx264", "yuv420p", "video/mp4", codec_options={"crf": "14"}, mux_options={"movflags": "+faststart"},
    ),
    "mkv": VideoFormat("matroska", "ffv1", "bgr0", "video/x-matroska"),
    "mov": VideoFormat("mov", "prores_ks", "yuv422p10le", "video/quicktime", codec_options={"profile": "3"}),
}
# The model reads RGB frames from this intermediate. Keep full chroma and avoid a lossy H.264 generation.
_RGB_TEMPLATE_MP4 = VideoFormat("mp4", "libx264rgb", "rgb24", "video/mp4", codec_options={"crf": "0"})
_ALPHA_VIDEO_FORMATS = {
    "mkv": VideoFormat("matroska", "ffv1", "bgra", "video/x-matroska"),
    "mov": VideoFormat(
        "mov", "prores_ks", "yuva444p10le", "video/quicktime",
        codec_options={"profile": "4", "alpha_bits": "16"},
    ),
}


def frame_has_alpha(frame) -> bool:
    if any(component.is_alpha for component in frame.format.components):
        return True
    return frame.format.has_palette and bool((frame.to_ndarray(format="rgba")[:, :, 3] < 255).any())


def decode_video_frames(av, container, stream):
    # FFmpeg's native VP8/VP9 decoders ignore WebM's auxiliary alpha packets.
    decoder_name = {"vp8": "libvpx", "vp9": "libvpx-vp9"}.get(stream.codec_context.name)
    if decoder_name and stream.metadata.get("alpha_mode") == "1":
        decoder = av.CodecContext.create(decoder_name, "r")
        decoder.extradata = stream.codec_context.extradata
        for packet in container.demux(stream):
            yield from decoder.decode(packet)
    else:
        yield from container.decode(stream)


def write_video(
    target: Path,
    frames,
    *,
    fps: int | Fraction,
    resolution: tuple[int, int],
    vformat: str,
    audio: Path | None = None,
    preserve_alpha: bool = False,
    audio_min_duration: Fraction = Fraction(0),
    lossless_rgb: bool = False,
    lossless_yuv: str | None = None,
) -> int:
    """Encode a frame iterator, with optional audio from a mixed audio or video file."""
    if vformat not in VIDEO_FORMATS:
        raise ValueError(f"Unsupported video format: {vformat!r}.")
    if fps <= 0:
        raise ValueError("Video frame rate must be positive.")
    width, height = resolution
    if any(size < 2 or size % 2 for size in resolution):
        raise ValueError("Video dimensions must be positive even numbers.")
    profile = VIDEO_FORMATS[vformat]
    if lossless_yuv is not None:
        profile = VideoFormat(profile.container, "libx264", lossless_yuv, profile.mime, codec_options={"crf": "0"})
    elif lossless_rgb and vformat == "mp4":
        profile = _RGB_TEMPLATE_MP4
    elif preserve_alpha:
        profile = _ALPHA_VIDEO_FORMATS.get(vformat, profile)
    frame_time_base = 1 / Fraction(fps)

    with pyav() as av, TemporaryDirectory(prefix=".render-", dir=target.parent) as work, ExitStack() as stack:
        staged = Path(work) / target.name
        container = stack.enter_context(av.open(str(staged), "w", format=profile.container, options=profile.mux_options))
        video = container.add_stream(profile.codec, rate=fps, options=profile.codec_options)
        video.width = width
        video.height = height
        video.pix_fmt = profile.pix_fmt
        video.codec_context.sample_aspect_ratio = Fraction(1)
        video.codec_context.time_base = frame_time_base
        if lossless_yuv is not None:
            first = next(frames, None)
            if first is None:
                raise ValueError("Video has no frames to encode.")
            frames = chain((first,), frames)
            video.codec_context.colorspace = first.colorspace
            video.codec_context.color_range = first.color_range

        audio_stream = None
        audio_frames = iter(())
        if audio is not None:
            sound = stack.enter_context(av.open(str(audio)))
            if sound.streams.audio:
                source_stream = sound.streams.audio[0]
                aac_rates = av.Codec("aac", "w").audio_rates
                rate = source_stream.rate if source_stream.rate in aac_rates else 48000
                layout = "mono" if source_stream.channels == 1 else "stereo"
                audio_stream = container.add_stream("aac", rate=rate, layout=layout)
                audio_stream.codec_context.time_base = Fraction(1, rate)
                audio_frames = resample_audio(
                    av, sound, source_stream, rate=rate, layout=layout, sample_format="fltp",
                    minimum_samples=math.ceil(rate * audio_min_duration),
                )
        pending = next(audio_frames, None)

        frame_count = 0
        for frame_count, frame in enumerate(frames, start=1):
            if (frame.width, frame.height, frame.format.name) != (width, height, profile.pix_fmt):
                frame = frame.reformat(width=width, height=height, format=profile.pix_fmt, interpolation="LANCZOS")
            frame.pts = frame_count - 1
            frame.time_base = frame_time_base
            for packet in video.encode(frame):
                container.mux(packet)
            while pending is not None and pending.pts * pending.time_base < frame_count * frame_time_base:
                for packet in audio_stream.encode(pending):
                    container.mux(packet)
                pending = next(audio_frames, None)

        if frame_count == 0:
            raise ValueError("Video has no frames to encode.")
        for packet in video.encode():
            container.mux(packet)
        if audio_stream is not None:
            while pending is not None:
                for packet in audio_stream.encode(pending):
                    container.mux(packet)
                pending = next(audio_frames, None)
            for packet in audio_stream.encode():
                container.mux(packet)
        stack.close()
        staged.replace(target)
    return frame_count


def _cfr_frames(av, source, stream, fps: int | Fraction):
    graph = av.filter.Graph()
    input_node = graph.add_buffer(template=stream)
    fps_node = graph.add("fps", f"fps={fps}")
    sink = graph.add("buffersink")
    input_node.link_to(fps_node)
    fps_node.link_to(sink)
    graph.configure()
    for frame in source.decode(stream):
        graph.push(frame)
        while True:
            try:
                yield graph.pull()
            except av.error.BlockingIOError:
                break
    graph.push(None)
    while True:
        try:
            yield graph.pull()
        except av.error.EOFError:
            break


def _apply_template_alpha(av, frames, first_mask, masks, *, width: int, height: int):
    # Read the matte as a fourth channel, as in LiveTalk's VideoReader.
    mask = first_mask.reformat(width=width, height=height, format="rgba").to_ndarray()[:, :, 3]
    for index, frame in enumerate(frames):
        if index:
            following = next(masks, None)
            if following is not None:
                mask = following.reformat(width=width, height=height, format="rgba").to_ndarray()[:, :, 3]
        rgba = frame.to_ndarray(format="rgba")
        rgba[:, :, 3] = mask
        yield av.VideoFrame.from_ndarray(rgba, format="rgba")


def transcode_video(
    source: Path, target: Path, *, fps: int | None, vformat: str, alpha_source: Path | None = None,
) -> tuple[int, int, int]:
    """Encode the model's output and restore a template matte if its intermediate video is opaque."""
    with pyav() as av, av.open(str(source)) as container, ExitStack() as stack:
        if not container.streams.video:
            raise ValueError(f"Media has no video stream: {source.name}")
        stream = container.streams.video[0]
        rate = fps or stream.average_rate or stream.guessed_rate
        if not rate:
            raise ValueError(f"Video frame rate is unavailable: {source.name}")
        width, height = stream.width, stream.height
        frames = stack.enter_context(closing(_cfr_frames(av, container, stream, rate)))
        first = next(frames, None)
        if first is None:
            raise ValueError(f"Media has no video frames: {source.name}")

        output_frames = chain((first,), frames)
        preserve_alpha = frame_has_alpha(first)
        if not preserve_alpha and alpha_source is not None and vformat in _ALPHA_VIDEO_FORMATS:
            template = stack.enter_context(av.open(str(alpha_source)))
            if template.streams.video:
                masks = stack.enter_context(closing(_cfr_frames(av, template, template.streams.video[0], rate)))
                first_mask = next(masks, None)
                if first_mask is not None and frame_has_alpha(first_mask):
                    output_frames = _apply_template_alpha(
                        av, output_frames, first_mask, masks, width=width, height=height,
                    )
                    preserve_alpha = True

        count = write_video(
            target, output_frames, fps=rate, resolution=(width, height), vformat=vformat,
            audio=source if container.streams.audio else None, preserve_alpha=preserve_alpha,
        )
        return width, height, count
