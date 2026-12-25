from __future__ import annotations

import wave

import numpy as np
import pytest

from omnirt.media.timeline import MotionClip, render_template, render_timeline
from omnirt.media.video import write_video


@pytest.mark.parametrize(("vformat", "codec"), [("mp4", "h264"), ("mkv", "ffv1"), ("mov", "prores")])
def test_pyav_timeline_renders_track_priority_source_offsets_static_gaps_and_audio(
    tmp_path, vformat, codec,
):
    av = pytest.importorskip("av")

    def make_asset(name, channel, levels):
        asset = tmp_path / f"{name}.mkv"
        images = []
        for level in levels:
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            image[:, :, channel] = level
            images.append(av.VideoFrame.from_ndarray(image, format="rgb24"))
        write_video(asset, iter(images), fps=10, resolution=(16, 16), vformat="mkv")
        return asset

    static = make_asset("static", 2, (24, 90, 190))
    sources = {
        "base": make_asset("base", 0, range(24, 241, 24)),
        "higher": make_asset("higher", 1, (230,) * 4),
        "later": make_asset("later", 2, (230,) * 4),
    }
    mixed = tmp_path / "mixed.wav"
    with wave.open(str(mixed), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x80\x10" * 25600)

    target = tmp_path / f"timeline.{vformat}"
    count = render_timeline(
        target,
        clips=[
            MotionClip("base", 0, 0.5, 0.8, 0.2, 0.45, 0.5),
            MotionClip("higher", 1, 0.7, 0.2),
            MotionClip("later", 1, 0.8, 0.1),
        ],
        sequences=sources, static_sources=[static], duration=2.0,
        fps=10, resolution=(16, 16), audio=mixed,
    )
    assert count == 16
    with av.open(str(target)) as rendered:
        assert rendered.streams.video[0].codec_context.name == codec
        assert rendered.streams.audio[0].codec_context.name == "aac"
        rgb = [frame.to_ndarray(format="rgb24")[8, 8] for frame in rendered.decode(video=0)]
    assert len(rgb) == count
    assert [int(color[2]) for color in rgb[:5]] == pytest.approx([24, 90, 190, 90, 24], abs=6)
    assert [int(rgb[i][0]) for i in (5, 6, 9, 12)] == pytest.approx([72, 72, 120, 120], abs=6)
    assert rgb[7][1] > 200
    assert rgb[8][2] > 200
    with av.open(str(target)) as rendered:
        assert sum(frame.samples for frame in rendered.decode(audio=0)) >= 25600


def test_timeline_does_not_publish_video_when_a_later_span_has_no_source(tmp_path):
    av = pytest.importorskip("av")
    asset = tmp_path / "motion.mp4"
    image = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24")
    write_video(asset, iter([image]), fps=10, resolution=(16, 16), vformat="mp4")

    target = tmp_path / "result.mp4"
    with pytest.raises(ValueError, match="requires static or avatar source footage"):
        render_timeline(
            target, clips=[MotionClip("motion", 0, 0, 0.1)],
            sequences={"motion": asset}, duration=0.3, fps=10,
        )
    assert list(tmp_path.iterdir()) == [asset]


@pytest.mark.parametrize("vformat", ["mkv", "mov", "mp4"])
def test_timeline_matches_audio_and_preserves_transparent_source_and_padding(tmp_path, vformat):
    av = pytest.importorskip("av")
    source = tmp_path / "transparent.mkv"
    rgba = np.zeros((16, 32, 4), dtype=np.uint8)
    rgba[:, :, 0] = 200
    rgba[:, :16, 3] = 72
    rgba[:, 16:, 3] = 200
    write_video(
        source, [av.VideoFrame.from_ndarray(rgba, format="rgba")],
        fps=25, resolution=(32, 16), vformat="mkv", preserve_alpha=True,
    )

    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\0" * 10000)  # 0.625 s needs 16 frames at 25 fps.

    target = tmp_path / f"template.{vformat}"
    args = dict(
        clips=[MotionClip("clip", 0, 0, 0.2)],
        sequences={"clip": source}, duration=4, resolution=(32, 32),
        vformat=vformat, fps=25, audio=audio, mux_audio=False,
    )
    assert render_timeline(target, **args) == 16
    with av.open(str(target)) as output:
        stream = output.streams.video[0]
        assert not output.streams.audio
        assert any(component.is_alpha for component in stream.format.components) == (vformat != "mp4")
        decoded = list(output.decode(stream))
        assert len(decoded) == 16
        pixels = decoded[-1].to_ndarray(format="rgba")
        if vformat == "mp4":
            assert stream.codec_context.name == "h264"
            assert (pixels[:, :, 3] == 255).all()
            assert pixels[16, 8, 0] > 190
        else:
            assert [int(pixels[row, col, 3]) for row, col in [(0, 0), (16, 8), (16, 24)]] == pytest.approx(
                [0, 72, 200], abs=2,
            )


def test_timeline_mux_pads_short_audio_with_silence(tmp_path):
    av = pytest.importorskip("av")
    asset = tmp_path / "motion.mp4"
    image = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24")
    write_video(asset, [image], fps=25, resolution=(16, 16), vformat="mp4")
    audio = tmp_path / "short.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wave_samples = (12000 * np.sin(np.arange(6400) * (2 * np.pi * 440 / 16000))).astype("<i2")
        wav.writeframes(wave_samples.tobytes())

    target = tmp_path / "result.mp4"
    assert render_timeline(
        target, clips=[MotionClip("motion", 0, 0, 1.2)], sequences={"motion": asset}, audio=audio,
    ) == 30
    with av.open(str(target)) as output:
        stream = output.streams.audio[0]
        assert float(stream.duration * stream.time_base) == pytest.approx(1.2, abs=0.02)
        samples = np.concatenate([frame.to_ndarray().ravel() for frame in output.decode(stream)])
    assert np.max(np.abs(samples[2000:4000])) > 0.1
    assert np.max(np.abs(samples[10000:])) < 0.001


@pytest.mark.parametrize(("vformat", "lossless_rgb"), [("mkv", False), ("mp4", True)])
def test_timeline_preserves_fine_color_detail_and_pads_odd_dimensions(tmp_path, vformat, lossless_rgb):
    av = pytest.importorskip("av")
    source = tmp_path / "source.mkv"
    # Adjacent pixels have distinct chroma that 4:2:0 cannot represent.
    pixels = np.random.default_rng(42).integers(0, 256, (31, 47, 3), dtype=np.uint8)
    with av.open(str(source), "w") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width, stream.height, stream.pix_fmt = 47, 31, "bgr0"
        for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    target = tmp_path / f"rendered.{vformat}"
    render_timeline(
        target, clips=[MotionClip("clip", 0, 0, 0.08)], sequences={"clip": source}, lossless_rgb=lossless_rgb,
    )
    with av.open(str(target)) as container:
        frames = list(container.decode(video=0))
    assert len(frames) == 2
    for frame in frames:
        decoded = frame.to_ndarray(format="rgb24")
        assert decoded.shape == (32, 48, 3)
        np.testing.assert_array_equal(decoded[:31, :47], pixels)
        assert not decoded[-1].any() and not decoded[:, -1].any()


def test_timeline_resizes_transparent_edges_without_color_bleed(tmp_path):
    av = pytest.importorskip("av")
    source = tmp_path / "source.mkv"
    pixels = np.zeros((32, 32, 4), dtype=np.uint8)
    pixels[:, :16] = (255, 0, 0, 255)
    pixels[:, 16:] = (0, 0, 255, 0)
    write_video(
        source, [av.VideoFrame.from_ndarray(pixels, format="rgba")],
        fps=25, resolution=(32, 32), vformat="mkv", preserve_alpha=True,
    )
    target = tmp_path / "resized.mkv"
    render_timeline(
        target, clips=[MotionClip("clip", 0, 0, 0.04)], sequences={"clip": source}, resolution=(16, 16),
    )
    with av.open(str(target)) as container:
        rgba = next(container.decode(video=0)).to_ndarray(format="rgba")
    edge = rgba[(rgba[:, :, 3] > 0) & (rgba[:, :, 3] < 255)]
    assert len(edge) > 0
    assert not edge[:, 2].any()


def test_mov_template_copies_prores_packets_without_resizing_or_reencoding(tmp_path):
    av = pytest.importorskip("av")
    source = tmp_path / "motion.mov"
    rgba = np.random.default_rng(7).integers(0, 256, (4, 16, 32, 4), dtype=np.uint8)
    write_video(
        source, (av.VideoFrame.from_ndarray(frame, format="rgba") for frame in rgba),
        fps=25, resolution=(32, 16), vformat="mov", preserve_alpha=True,
    )
    target, count = render_template(
        tmp_path, clips=[MotionClip("motion", 0, 0, 0.16, source_start=0.04, playback_rate=0.5)],
        sequences={"motion": source}, resolution=(64, 64),
    )
    assert target.name == "template.mov"
    assert count == 4
    with av.open(str(source)) as original, av.open(str(target)) as template:
        video = template.streams.video[0]
        assert (video.width, video.height, video.average_rate) == (32, 16, 25)
        assert video.pix_fmt == original.streams.video[0].pix_fmt
        packets = [bytes(packet) for packet in original.demux(video=0) if packet.size]
        selected = [bytes(packet) for packet in template.demux(video=0) if packet.size]
        assert selected == [packets[1], packets[1], packets[2], packets[2]]


@pytest.mark.parametrize("extension", ["mp4", "mov"])
def test_interframe_template_keeps_native_yuv_planes(tmp_path, extension):
    av = pytest.importorskip("av")
    source = tmp_path / f"source.{extension}"
    pixels = np.random.default_rng(42).integers(0, 256, (4, 32, 64, 3), dtype=np.uint8)
    write_video(
        source, (av.VideoFrame.from_ndarray(frame, format="rgb24") for frame in pixels),
        fps=25, resolution=(64, 32), vformat="mp4",
    )
    target, count = render_template(
        tmp_path, clips=[MotionClip("motion", 0, 0, 0.08, source_start=0.04)],
        sequences={"motion": source}, resolution=(32, 32),
    )
    assert target.name == f"template.{extension}"
    with av.open(str(source)) as original, av.open(str(target)) as template:
        frames = list(original.decode(video=0))
        selected = list(template.decode(video=0))
        assert len(selected) == count == 2
        for before, after in zip(frames[1:3], selected):
            assert before.format.name == after.format.name
            np.testing.assert_array_equal(before.to_ndarray(), after.to_ndarray())
