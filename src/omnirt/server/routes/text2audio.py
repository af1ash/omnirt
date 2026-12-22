"""Text-to-audio realtime streaming routes."""

from __future__ import annotations

import asyncio
import io
import logging
import sqlite3
import time
from typing import Any, Literal
import wave

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import AliasChoices, BaseModel, Field

from omnirt.models.indextts.voice_catalog import resolve_livetalk_prompt
from omnirt.server.schemas import Text2AudioSynthesizeRequest, Text2AudioWarmupRequest

router = APIRouter()
log = logging.getLogger(__name__)
_INDEXTTS_MODEL_VERSIONS = {
    "indextts2": "2",
    "indextts-2": "2",
    "indextts2_5": "2.5",
    "indextts-2.5": "2.5",
}


class IndexTTSSynthesizeRequest(BaseModel):
    text: str = Field(default="")
    message: str | None = None
    voice: str | None = None
    voice_id: str | None = None
    model: str | None = None
    model_name: str | None = None
    lang: str | None = Field(default=None, validation_alias=AliasChoices("lang", "language"))
    duration_factor: float | None = Field(default=None, ge=0.5, le=2.0)
    audio_format: Literal["pcm_s16le", "wav"] = "pcm_s16le"
    stream: bool = Field(default=True, validation_alias=AliasChoices("stream", "streaming"))
    max_text_tokens_per_segment: int | None = None
    quick_streaming_tokens: int | None = None
    interval_silence_ms: int | None = None
    do_sample: bool | None = None
    top_p: float | None = None
    top_k: int | None = None
    temperature: float | None = None
    num_beams: int | None = None
    repetition_penalty: float | None = None
    max_mel_tokens: int | None = None
    streaming_mode: str | None = None
    token_window_size: int | None = None
    token_window_hop: int | None = None
    token_window_context: int | None = None
    token_window_overlap_ms: int | None = None
    emo_alpha: float | None = Field(default=None, ge=0, le=1)
    emo_prompt_id: str | None = None
    emo_vector: list[float] | None = None
    use_emo_text: bool | None = None
    emo_text: str | None = None
    emo_audio_prompt: str | None = None
    use_random: bool | None = None

    def runtime_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {}
        for key in (
            "model",
            "lang",
            "duration_factor",
            "max_text_tokens_per_segment",
            "quick_streaming_tokens",
            "interval_silence_ms",
            "do_sample",
            "top_p",
            "top_k",
            "temperature",
            "num_beams",
            "repetition_penalty",
            "max_mel_tokens",
            "streaming_mode",
            "token_window_size",
            "token_window_hop",
            "token_window_context",
            "token_window_overlap_ms",
            "emo_alpha",
            "emo_vector",
            "use_emo_text",
            "emo_text",
            "emo_audio_prompt",
            "use_random",
        ):
            value = getattr(self, key)
            if value is not None:
                config[key] = value
        return config


def _runtime(request: Request) -> Any | None:
    return getattr(request.app.state, "indextts_runtime", None)


def _status_payload(runtime: Any | None) -> dict[str, object]:
    if runtime is None:
        return {
            "id": "indextts",
            "connected": False,
            "reason": "runtime_disabled",
        }
    status = dict(runtime.status())
    ready = bool(status.get("ready"))
    status.update(
        {
            "id": "indextts",
            "connected": ready,
            "reason": "runtime" if ready else "runtime_not_ready",
        }
    )
    return status


def _models_payload(request: Request) -> dict[str, object]:
    status = _status_payload(_runtime(request))
    return {
        "adapter_schema": "text2audio.service.v1",
        "models": ["indextts"],
        "statuses": [status],
        "input_contract": {
            "text": "required",
            "model": "optional, defaults to indextts",
            "voice": "optional speaker profile id",
            "prompt_audio": "optional provider-specific reference audio path",
            "reference_text": "optional reference transcript",
            "config": "provider-specific generation settings",
        },
        "output_contract": {
            "stream": "audio/L16 pcm_s16le chunks by default",
            "artifact": "audio/wav when audio_format=wav or stream=false",
        },
    }


def _health_payload(request: Request) -> dict[str, object]:
    statuses = [_status_payload(_runtime(request))]
    return {
        "ok": all(bool(item.get("connected")) for item in statuses),
        "adapter_schema": "text2audio.service.v1",
        "statuses": statuses,
    }


def _metrics_payload(request: Request) -> dict[str, object]:
    runtime = _runtime(request)
    status = _status_payload(runtime)
    return {
        "adapter_schema": "text2audio.service.v1",
        "model_count": 1,
        "ready_count": 1 if status.get("connected") else 0,
        "statuses": [status],
        "timestamp": time.time(),
    }


@router.get("/v1/text2audio/models")
async def list_text2audio_models(request: Request) -> dict[str, object]:
    return _models_payload(request)


@router.get("/models")
async def list_root_text2audio_models(request: Request) -> dict[str, object]:
    return _models_payload(request)


@router.get("/v1/text2audio/health")
@router.get("/health")
async def text2audio_health(request: Request) -> dict[str, object]:
    return _health_payload(request)


@router.get("/v1/text2audio/metrics")
@router.get("/metrics")
async def text2audio_metrics(request: Request) -> dict[str, object]:
    return _metrics_payload(request)


@router.post("/v1/text2audio/warmup")
@router.post("/warmup")
async def text2audio_warmup(payload: Text2AudioWarmupRequest, request: Request) -> dict[str, object]:
    if payload.model != "indextts":
        raise HTTPException(status_code=404, detail=f"Unknown text2audio model: {payload.model}")
    runtime = _runtime(request)
    if runtime is None:
        raise HTTPException(status_code=503, detail="IndexTTS runtime is disabled.")
    warmup = getattr(runtime, "warmup", None)
    if not callable(warmup):
        raise HTTPException(status_code=501, detail="Runtime does not support warmup.")
    started = time.perf_counter()
    warmup(text=payload.text, max_chunks=payload.max_chunks)
    return {
        "ok": True,
        "model": payload.model,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
    }


async def _synthesize_response(
    runtime: Any,
    text: str,
    *,
    voice: str | None,
    config: dict[str, Any],
    stream_pcm: bool,
    headers: dict[str, str] | None = None,
) -> Response:
    async def stream():
        try:
            async for chunk in runtime.synthesize_pcm_stream(text, voice=voice, config=config):
                if chunk:
                    yield chunk
        except Exception as exc:
            raise RuntimeError(f"IndexTTS synthesis failed: {exc}") from exc

    sample_rate = int(getattr(runtime, "sample_rate", 16000) or 16000)
    response_headers = {**(headers or {}), "x-audio-sample-rate": str(sample_rate)}
    if stream_pcm:
        return StreamingResponse(stream(), media_type=f"audio/L16; rate={sample_rate}; channels=1", headers=response_headers)

    try:
        pcm = await asyncio.to_thread(runtime.synthesize_pcm, text, voice=voice, config=config)
    except Exception as exc:
        log.exception("IndexTTS file synthesis failed")
        raise HTTPException(status_code=502, detail="IndexTTS file synthesis failed.") from exc
    if not pcm:
        raise HTTPException(status_code=502, detail="IndexTTS returned no audio samples.")
    if len(pcm) % 2:
        raise HTTPException(status_code=502, detail="IndexTTS returned an incomplete PCM sample.")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    response_headers["content-disposition"] = 'attachment; filename="speech.wav"'
    return Response(buffer.getvalue(), media_type="audio/wav", headers=response_headers)


@router.post("/v1/text2audio/stream")
async def synthesize_text2audio(payload: Text2AudioSynthesizeRequest, request: Request) -> Response:
    runtime = _runtime(request)
    if payload.model != "indextts" and payload.model != getattr(runtime, "model", None):
        raise HTTPException(status_code=404, detail=f"Unknown text2audio model: {payload.model}")
    if runtime is None:
        raise HTTPException(status_code=503, detail="IndexTTS runtime is disabled.")
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    return await _synthesize_response(
        runtime,
        text,
        voice=payload.voice or payload.speaker_profile,
        config={
            **payload.config,
            **({"reference_text": payload.reference_text} if payload.reference_text else {}),
            **({"prompt_audio": payload.prompt_audio} if payload.prompt_audio else {}),
        },
        stream_pcm=payload.stream and payload.audio_format == "pcm_s16le",
        headers={"x-omnirt-adapter-schema": "text2audio.service.v1", "x-omnirt-model": payload.model},
    )


@router.post("/v1/text2audio/indextts")
async def synthesize_indextts(
    payload: IndexTTSSynthesizeRequest,
    request: Request,
    outformat: Literal["raw"] | None = None,
    async_: bool = False,
    callback: str = "",
) -> Response:
    runtime = _runtime(request)
    if runtime is None:
        raise HTTPException(status_code=503, detail="IndexTTS runtime is disabled.")
    if async_ or callback:
        raise HTTPException(status_code=400, detail="This endpoint supports synchronous audio creation only.")
    text = payload.text.strip() or (payload.message or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    model_name = (payload.model_name or "").strip().rsplit("/", 1)[-1].lower()
    version = getattr(runtime, "model_version", None)
    requested_version = _INDEXTTS_MODEL_VERSIONS.get(model_name)
    if model_name not in {"", "indextts"} and (requested_version is None or requested_version != version):
        raise HTTPException(status_code=400, detail=f"The service cannot synthesize with model_name={payload.model_name!r}.")
    if payload.duration_factor not in (None, 1.0) and version == "2":
        raise HTTPException(status_code=400, detail="duration_factor requires IndexTTS-2.5.")

    config = payload.runtime_config()
    livetalk_request = payload.message is not None or payload.voice_id is not None or payload.emo_prompt_id is not None
    if livetalk_request:
        config.setdefault("lang", "zh")
    try:
        for voice_id, material_type, key in (
            (payload.voice_id, "timbre", "prompt_audio"),
            (payload.emo_prompt_id, "emotion", "emo_audio_prompt"),
        ):
            if voice_id and voice_id.strip():
                config[key] = await asyncio.to_thread(resolve_livetalk_prompt, voice_id.strip(), material_type)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="voice_id and emo_prompt_id must be LiveTalk UUIDs.") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, sqlite3.Error) as exc:
        log.exception("LiveTalk voice catalog is unavailable")
        raise HTTPException(status_code=503, detail="LiveTalk voice catalog is unavailable.") from exc

    return await _synthesize_response(
        runtime,
        text,
        voice=payload.voice,
        config=config,
        stream_pcm=not (livetalk_request or outformat or not payload.stream or payload.audio_format == "wav"),
    )
