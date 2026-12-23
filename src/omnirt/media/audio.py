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
        else:
            duration = sum(frame.samples / frame.sample_rate for frame in source.decode(stream))
        if duration <= 0:
            raise ValueError(f"Audio duration must be positive: {path.name}")
        return duration


def resample_audio(av, container, stream, *, rate: int, layout: str, sample_format: str, minimum_samples: int = 0):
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
    while position < minimum_samples:
        silence = av.AudioFrame(format=sample_format, layout=layout, samples=min(4096, minimum_samples - position))
        for plane in silence.planes:
            plane.update(bytes(plane.buffer_size))
        silence.sample_rate = rate
        silence.pts = position
        silence.time_base = Fraction(1, rate)
        position += silence.samples
        yield silence


def write_driving_wav(
    source: Path, target: Path, *, sample_rate: int, sample_count: int | None = None,
) -> int:
    if sample_count is not None and sample_count < 1:
        raise ValueError("Driving WAV requires a positive sample count.")
    with pyav() as av, av.open(str(source)) as input_audio, wave.open(str(target), "wb") as wav:
        if not input_audio.streams.audio:
            raise ValueError(f"Media has no audio stream: {source.name}")
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        remaining = sample_count
        for frame in resample_audio(
            av, input_audio, input_audio.streams.audio[0], rate=sample_rate, layout="mono", sample_format="s16",
            minimum_samples=sample_count or 0,
        ):
            count = frame.samples if remaining is None else min(remaining, frame.samples)
            wav.writeframesraw(frame.to_ndarray().ravel()[:count].astype("<i2", copy=False).tobytes())
            if remaining is not None:
                remaining -= count
                if remaining == 0:
                    break
        samples = wav.getnframes()
        if samples == 0:
            raise ValueError(f"Media has no decoded audio samples: {source.name}")
        return samples
