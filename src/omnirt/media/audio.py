"""Decode and resample audio for rendering and model inputs."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import wave

from omnirt.media._av import pyav


def audio_duration(path: Path) -> float:
    with pyav() as av, av.open(str(path)) as source:
        if not source.streams.audio:
            raise ValueError(f"Media has no audio stream: {path.name}")
        stream = source.streams.audio[0]
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif source.duration is not None:
            duration = source.duration / av.time_base
        else:
            duration = sum(frame.samples / frame.sample_rate for frame in source.decode(stream))
        if duration <= 0:
            raise ValueError(f"Audio duration must be positive: {path.name}")
        return duration


def resample_audio(av, container, stream, *, rate: int, layout: str, sample_format: str):
    resampler = av.AudioResampler(format=sample_format, layout=layout, rate=rate)
    position = 0
    for frame in container.decode(stream):
        # Use a continuous sample clock for the mixed audio.
        frame.pts = None
        for converted in resampler.resample(frame):
            converted.pts = position
            converted.time_base = Fraction(1, rate)
            position += converted.samples
            yield converted
    for converted in resampler.resample(None):
        converted.pts = position
        converted.time_base = Fraction(1, rate)
        position += converted.samples
        yield converted


def write_driving_wav(source: Path, target: Path, *, sample_rate: int, sample_count: int) -> None:
    with pyav() as av, av.open(str(source)) as input_audio, wave.open(str(target), "wb") as wav:
        if not input_audio.streams.audio:
            raise ValueError(f"Media has no audio stream: {source.name}")
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        remaining = sample_count
        for frame in resample_audio(
            av, input_audio, input_audio.streams.audio[0], rate=sample_rate, layout="mono", sample_format="s16",
        ):
            count = min(remaining, frame.samples)
            wav.writeframesraw(frame.to_ndarray().ravel()[:count].astype("<i2", copy=False).tobytes())
            remaining -= count
            if remaining == 0:
                break
        while remaining:
            count = min(remaining, sample_rate)
            wav.writeframesraw(bytes(count * 2))
            remaining -= count
