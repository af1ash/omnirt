from __future__ import annotations

import io
import sqlite3
import struct
import wave
from uuid import UUID

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient

from omnirt.server import create_app


@pytest.mark.parametrize(
    ("path", "options", "model_version"),
    [
        ("stream", {"audio_format": "wav", "config": {"lang": "EN"}}, "2"),
        ("indextts", {"audio_format": "wav", "lang": "EN"}, "2.5"),
        ("stream", {"stream": False, "config": {"lang": "EN"}}, "2.5"),
        ("indextts", {"streaming": False, "lang": "EN"}, "2.5"),
    ],
)
def test_indextts_file_routes_encode_the_complete_model_waveform(monkeypatch, tmp_path, path, options, model_version) -> None:
    from omnirt.models.indextts.runtime import IndexTTSStreamingRuntime
    from omnirt.server.text2audio_app import create_text2audio_app

    prompt = tmp_path / "prompt.wav"
    cfg = tmp_path / "config.yaml"
    for file in (prompt, cfg, tmp_path / "codec.pth"):
        file.touch()
    runtime = IndexTTSStreamingRuntime(
        model=f"IndexTeam/IndexTTS-{model_version}",
        model_dir=str(tmp_path),
        cfg_path=str(cfg),
        prompt_audio=str(prompt),
        model_sample_rate=22050,
    )

    class FakeIndexTTS:
        def infer(self, spk_audio_prompt, text, output_path, *, stream_return, lang=None, **kwargs):
            assert spk_audio_prompt == str(prompt)
            assert output_path is None
            assert stream_return is False
            assert lang == ("EN" if model_version == "2.5" else None)
            if text == "empty":
                return None
            samples = np.linspace(1000, -1000, 2400, dtype=np.int16)
            # The upstream checkout uses (samples, 1); LiveTalk's 2.5 fork uses (1, samples).
            mono = samples[None, :] if path == "indextts" else samples[:, None]
            return 24000, mono

    runtime._engine = FakeIndexTTS()
    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.text2audio_app.create_indextts_runtime_from_env", lambda: runtime)
    client = TestClient(create_text2audio_app())
    url = f"/v1/text2audio/{path}"
    payload = {"text": "Hello", "model": runtime.model, **options}
    response = client.post(url, json=payload)

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["content-disposition"] == 'attachment; filename="speech.wav"'
    assert int(response.headers["content-length"]) == len(response.content)
    with wave.open(io.BytesIO(response.content), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (16000, 1, 2, 1600)
        assert wav.readframes(1) == struct.pack("<h", 1000)
        wav.setpos(1599)
        assert wav.readframes(1) == struct.pack("<h", -1000)
    assert client.post(url, json={**payload, "text": "empty"}).status_code == 502


def test_indextts_accepts_livetalk_audio_create_params(monkeypatch, tmp_path) -> None:
    from omnirt.models.indextts.runtime import IndexTTSStreamingRuntime
    from omnirt.server.text2audio_app import create_text2audio_app

    voice_id = UUID("00000000-0000-0000-0000-000000000011")
    emotion_id = UUID("00000000-0000-0000-0000-000000000012")
    database = tmp_path / "db.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE digital_human_voice (id TEXT, status INTEGER, material_type TEXT, wav_file TEXT)")
        connection.executemany("INSERT INTO digital_human_voice VALUES (?, ?, ?, ?)", [
            (voice_id.hex, 1, "timbre", "timbre.wav"),
            (emotion_id.hex, 1, "emotion", "emotion.wav"),
        ])
    for name in ("timbre.wav", "emotion.wav", "config.yaml", "codec.pth"):
        (tmp_path / name).touch()
    monkeypatch.setenv("OMNIRT_LIVETALK_SQLITE_PATH", str(database))
    monkeypatch.delenv("OMNIRT_LIVETALK_MEDIA_ROOT", raising=False)
    runtime = IndexTTSStreamingRuntime(
        model="IndexTeam/IndexTTS-2.5", model_dir=str(tmp_path), cfg_path=str(tmp_path / "config.yaml"),
    )

    class FakeIndexTTS25:
        def infer(self, prompt, text, output_path, *, lang, duration_factor, emo_audio_prompt, emo_alpha, stream_return, **kwargs):
            assert prompt == str(tmp_path / "timbre.wav")
            assert emo_audio_prompt == str(tmp_path / "emotion.wav")
            assert (text, lang, duration_factor, emo_alpha, stream_return) == ("Hola", "ES", 0.75, 0.0, False)
            assert output_path is None
            return 16000, np.arange(32, dtype=np.int16)

    runtime._engine = FakeIndexTTS25()
    app = create_text2audio_app()
    app.state.indextts_runtime = runtime
    client = TestClient(app)
    path = "/v1/text2audio/indextts"
    payload = {
        "message": " Hola ", "model_name": "indextts2_5", "voice_id": str(voice_id),
        "emo_prompt_id": str(emotion_id), "emo_alpha": 0.0, "language": "es", "duration_factor": 0.75,
    }
    response = client.post(path, params={"outformat": "raw", "async_": "false"}, json=payload)
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(response.content), "rb") as wav:
        assert wav.getnframes() == 32
    assert client.post(path, json={**payload, "voice_id": str(emotion_id)}).status_code == 404
    assert client.post(path, json={**payload, "duration_factor": 10}).status_code == 422
    assert client.post(path, json={**payload, "model_name": "indextts2"}).status_code == 400


def test_text2audio_indextts_streams_l16_chunks(monkeypatch) -> None:
    class FakeRuntime:
        sample_rate = 16000

        def status(self):
            return {"ready": True, "model": "IndexTeam/IndexTTS-2"}

        async def synthesize_pcm_stream(self, text, *, voice=None, config=None):
            assert text == "你好，IndexTTS。"
            assert voice == "voice-a"
            assert config["quick_streaming_tokens"] == 8
            assert config["num_beams"] == 1
            assert config["top_p"] == 0.75
            assert config["max_mel_tokens"] == 640
            yield b"\x00\x00\x01\x00"
            yield b"\x02\x00"

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    client = TestClient(create_app(default_backend="cpu-stub"))

    response = client.post(
        "/v1/text2audio/indextts",
        json={
            "text": "你好，IndexTTS。",
            "voice": "voice-a",
            "quick_streaming_tokens": 8,
            "num_beams": 1,
            "top_p": 0.75,
            "max_mel_tokens": 640,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/L16")
    assert response.headers["x-audio-sample-rate"] == "16000"
    assert response.content == b"\x00\x00\x01\x00\x02\x00"



def test_text2audio_indextts_passes_token_window_config(monkeypatch) -> None:
    class FakeRuntime:
        sample_rate = 16000

        def status(self):
            return {"ready": True, "model": "IndexTeam/IndexTTS-2"}

        async def synthesize_pcm_stream(self, text, *, voice=None, config=None):
            assert text == "你好。"
            assert config["streaming_mode"] == "token_window"
            assert config["token_window_size"] == 16
            assert config["token_window_hop"] == 8
            assert config["token_window_overlap_ms"] == 80
            assert config["token_window_context"] == 24
            yield b"\x00\x00"

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    client = TestClient(create_app(default_backend="cpu-stub"))

    response = client.post(
        "/v1/text2audio/indextts",
        json={
            "text": "你好。",
            "streaming_mode": "token_window",
            "token_window_size": 16,
            "token_window_hop": 8,
            "token_window_overlap_ms": 80,
            "token_window_context": 24,
        },
    )

    assert response.status_code == 200
    assert response.content == b"\x00\x00"


def test_text2audio_indextts_passes_segment_quality_config(monkeypatch) -> None:
    class FakeRuntime:
        sample_rate = 16000

        def status(self):
            return {"ready": True, "model": "IndexTeam/IndexTTS-2"}

        async def synthesize_pcm_stream(self, text, *, voice=None, config=None):
            assert text == "你好。"
            assert config["streaming_mode"] == "segment"
            assert config["max_text_tokens_per_segment"] == 80
            assert config["quick_streaming_tokens"] == 4
            yield b"\x00\x00"

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    client = TestClient(create_app(default_backend="cpu-stub"))

    response = client.post(
        "/v1/text2audio/indextts",
        json={
            "text": "你好。",
            "streaming_mode": "segment",
            "max_text_tokens_per_segment": 80,
            "quick_streaming_tokens": 4,
        },
    )

    assert response.status_code == 200
    assert response.content == b"\x00\x00"


def test_text2audio_indextts_passes_emotion_config(monkeypatch) -> None:
    class FakeRuntime:
        sample_rate = 16000

        def status(self):
            return {"ready": True, "model": "IndexTeam/IndexTTS-2"}

        async def synthesize_pcm_stream(self, text, *, voice=None, config=None):
            assert text == "你好。"
            assert config["emo_alpha"] == 0.6
            assert config["use_emo_text"] is True
            assert config["emo_text"] == "开心、自然"
            assert config["use_random"] is False
            assert config["emo_vector"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8]
            assert config["emo_audio_prompt"] == "/tmp/indextts-emotion.wav"
            yield b"\x00\x00"

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    client = TestClient(create_app(default_backend="cpu-stub"))

    response = client.post(
        "/v1/text2audio/indextts",
        json={
            "text": "你好。",
            "emo_alpha": 0.6,
            "use_emo_text": True,
            "emo_text": "开心、自然",
            "use_random": False,
            "emo_vector": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8],
            "emo_audio_prompt": "/tmp/indextts-emotion.wav",
        },
    )

    assert response.status_code == 200
    assert response.content == b"\x00\x00"

def test_text2audio_indextts_status_disabled(monkeypatch) -> None:
    monkeypatch.delenv("OMNIRT_INDEXTTS_RUNTIME", raising=False)

    client = TestClient(create_app(default_backend="cpu-stub"))

    response = client.get("/v1/text2audio/models")

    assert response.status_code == 200
    assert response.json()["statuses"][0]["id"] == "indextts"
    assert response.json()["statuses"][0]["connected"] is False


def test_text2audio_only_app_exposes_status(monkeypatch) -> None:
    from omnirt.server.text2audio_app import create_text2audio_app

    class FakeRuntime:
        sample_rate = 16000

        def status(self):
            return {"ready": True, "model": "IndexTeam/IndexTTS-2"}

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.text2audio_app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    client = TestClient(create_text2audio_app())

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    response = client.get("/v1/text2audio/models")
    assert response.status_code == 200
    assert response.json()["statuses"][0]["connected"] is True

def test_text2audio_only_app_starts_indextts_warmup(monkeypatch) -> None:
    from omnirt.server.text2audio_app import create_text2audio_app

    calls: list[tuple[str, int]] = []

    class FakeRuntime:
        sample_rate = 16000

        def status(self):
            return {"ready": True, "model": "IndexTeam/IndexTTS-2"}

        def warmup(self, *, text="", max_chunks=1):
            calls.append((text, max_chunks))

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setenv("OMNIRT_INDEXTTS_PRELOAD", "1")
    monkeypatch.setenv("OMNIRT_INDEXTTS_WARMUP_TEXT", "启动预热")
    monkeypatch.setattr("omnirt.server.text2audio_app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    with TestClient(create_text2audio_app()) as client:
        assert client.get("/healthz").status_code == 200

    assert calls == [("启动预热", 1)]

def test_text2audio_models_exposes_indextts_streaming_boundary(monkeypatch) -> None:
    class FakeRuntime:
        sample_rate = 16000

        def status(self):
            return {
                "ready": True,
                "model": "IndexTeam/IndexTTS-2",
                "streaming": True,
                "streaming_granularity": "segment",
                "model_internal_streaming": False,
                "streaming_note": "IndexTTS2 stream_return yields complete s2mel/BigVGAN segments.",
            }

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    client = TestClient(create_app(default_backend="cpu-stub"))

    response = client.get("/v1/text2audio/models")

    status = response.json()["statuses"][0]
    assert status["streaming"] is True
    assert status["streaming_granularity"] == "segment"
    assert status["model_internal_streaming"] is False
    assert status["connected"] is True


def test_text2audio_generic_stream_route_uses_service_adapter_contract(monkeypatch) -> None:
    captured = {}

    class FakeRuntime:
        sample_rate = 24000

        def status(self):
            return {"ready": True, "model": "IndexTeam/IndexTTS-2"}

        async def synthesize_pcm_stream(self, text, *, voice=None, config=None):
            captured["text"] = text
            captured["voice"] = voice
            captured["config"] = config
            yield b"\x01\x00"

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    client = TestClient(create_app(default_backend="cpu-stub"))
    response = client.post(
        "/v1/text2audio/stream",
        json={
            "model": "indextts",
            "text": "你好。",
            "speaker_profile": "voice-a",
            "prompt_audio": "/tmp/reference.wav",
            "reference_text": "参考文本",
            "config": {"streaming_mode": "segment"},
        },
    )

    assert response.status_code == 200
    assert response.headers["x-omnirt-adapter-schema"] == "text2audio.service.v1"
    assert response.headers["x-audio-sample-rate"] == "24000"
    assert response.content == b"\x01\x00"
    assert captured == {
        "text": "你好。",
        "voice": "voice-a",
        "config": {
            "streaming_mode": "segment",
            "reference_text": "参考文本",
            "prompt_audio": "/tmp/reference.wav",
        },
    }


def test_text2audio_generic_health_metrics_and_warmup(monkeypatch) -> None:
    calls = []

    class FakeRuntime:
        sample_rate = 16000

        def status(self):
            return {"ready": True, "model": "IndexTeam/IndexTTS-2"}

        def warmup(self, *, text="", max_chunks=1):
            calls.append((text, max_chunks))

    monkeypatch.setenv("OMNIRT_INDEXTTS_RUNTIME", "1")
    monkeypatch.setattr("omnirt.server.app.create_indextts_runtime_from_env", lambda: FakeRuntime())

    client = TestClient(create_app(default_backend="cpu-stub"))

    assert client.get("/health").json()["ok"] is True
    models = client.get("/models").json()
    assert models["adapter_schema"] == "text2audio.service.v1"
    metrics = client.get("/v1/text2audio/metrics").json()
    assert metrics["ready_count"] == 1

    warmup = client.post("/warmup", json={"model": "indextts", "text": "启动预热", "max_chunks": 2})
    assert warmup.status_code == 200
    assert warmup.json()["ok"] is True
    assert calls == [("启动预热", 2)]
