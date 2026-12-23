"""Run LatentSync in its own CUDA Python environment."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from omnirt.core.base_pipeline import BasePipeline
from omnirt.core.registry import ModelCapabilities, register_model
from omnirt.core.types import Artifact, BackendUnavailableError, DependencyUnavailableError, GenerateRequest
from omnirt.media._av import MediaError
from omnirt.media.video import VIDEO_FORMATS, transcode_video
from omnirt.models.flashtalk.pipeline import probe_video_file


@dataclass(frozen=True)
class LatentSyncLaunch:
    repo_path: Path
    command: list[str]
    output_dir: Path
    timeout: float | None
    config: dict[str, Any]


@register_model(
    id="latentsync",
    task="audio2video",
    default_backend="cuda",
    execution_mode="subprocess",
    capabilities=ModelCapabilities(
        required_inputs=("video", "audio"),
        supported_config=("num_inference_steps", "guidance_scale", "seed", "output_dir", "fps", "vformat"),
        default_config={"num_inference_steps": 20, "guidance_scale": 1.5, "seed": 1247},
        artifact_kind="video",
        chain_role="avatar-render",
        supports_batching=False,
        backend_status={"cuda": "supported", "cpu-stub": "validation-only"},
        summary="Offline LatentSync lip synchronization using a template video and driving audio.",
        example="omnirt generate --task audio2video --model latentsync --video template.mp4 --audio voice.wav --backend cuda",
    ),
)
class LatentSyncPipeline(BasePipeline):
    def prepare_conditions(self, req: GenerateRequest) -> dict[str, Path]:
        paths = {}
        for name in ("video", "audio"):
            value = req.inputs.get(name)
            if not isinstance(value, (str, Path)) or not value:
                raise ValueError(f"LatentSync requires a local {name} file path.")
            path = Path(value).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"LatentSync input {name} file not found: {path}")
            paths[name] = path
        return paths

    def prepare_latents(self, req: GenerateRequest, conditions: dict[str, Path]) -> LatentSyncLaunch:
        if self.runtime.name != "cuda":
            raise BackendUnavailableError("LatentSync inference requires the CUDA backend.")

        repo_setting = os.environ.get("OMNIRT_LATENTSYNC_REPO_PATH")
        if not repo_setting:
            raise DependencyUnavailableError("Set OMNIRT_LATENTSYNC_REPO_PATH to a LatentSync checkout.")
        repo_path = Path(repo_setting).expanduser().resolve()
        python = self._repo_path(repo_path, "OMNIRT_LATENTSYNC_PYTHON_EXECUTABLE", ".venv/bin/python")
        unet_config = self._repo_path(repo_path, "OMNIRT_LATENTSYNC_UNET_CONFIG", "configs/unet/stage2_512.yaml")
        checkpoint = self._repo_path(repo_path, "OMNIRT_LATENTSYNC_CHECKPOINT", "checkpoints/latentsync_unet.pt")
        for path, label in (
            (repo_path / "scripts/inference.py", "inference script"),
            (python, "Python executable"),
            (unet_config, "UNet config"),
            (checkpoint, "UNet checkpoint"),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"LatentSync {label} not found: {path}")
        if not os.access(python, os.X_OK):
            raise PermissionError(f"LatentSync Python is not executable: {python}")

        config = {**self.model_spec.capabilities.default_config, **req.config}
        steps = int(config["num_inference_steps"])
        guidance = float(config["guidance_scale"])
        seed = int(config["seed"])
        if steps < 1:
            raise ValueError("num_inference_steps must be at least 1.")
        if not math.isfinite(guidance) or guidance < 0:
            raise ValueError("guidance_scale must be finite and non-negative.")
        if not -1 <= seed < 2**32:
            raise ValueError("seed must be -1 or an unsigned 32-bit integer.")

        command = [
            str(python), "-m", "scripts.inference",
            "--unet_config_path", str(unet_config),
            "--inference_ckpt_path", str(checkpoint),
            "--video_path", str(conditions["video"]),
            "--audio_path", str(conditions["audio"]),
            "--inference_steps", str(steps),
            "--guidance_scale", str(guidance),
            "--seed", str(seed),
        ]
        if os.environ.get("OMNIRT_LATENTSYNC_MODEL_DIR"):
            model_dir = self._repo_path(repo_path, "OMNIRT_LATENTSYNC_MODEL_DIR", "checkpoints")
            if not model_dir.is_dir():
                raise FileNotFoundError(f"LatentSync auxiliary model directory not found: {model_dir}")
            command.extend(["--model_dir", str(model_dir)])

        timeout_setting = os.environ.get("OMNIRT_LATENTSYNC_TIMEOUT")
        timeout = float(timeout_setting) if timeout_setting else None
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("OMNIRT_LATENTSYNC_TIMEOUT must be a positive number of seconds.")
        fps = config.get("fps")
        if fps is not None and (type(fps) is not int or fps < 1):
            raise ValueError("fps must be a positive integer.")
        vformat = config.get("vformat", "mp4")
        if not isinstance(vformat, str) or vformat not in VIDEO_FORMATS:
            raise ValueError("vformat must be mp4, mkv or mov.")
        output_dir = self.resolve_output_dir(req).resolve()
        config.update(num_inference_steps=steps, guidance_scale=guidance, seed=seed, output_dir=str(output_dir))
        return LatentSyncLaunch(repo_path, command, output_dir, timeout, config)

    def denoise_loop(
        self, latents: LatentSyncLaunch, conditions: Any, config: dict[str, Any]
    ) -> Artifact:
        del config
        with TemporaryDirectory(prefix="latentsync-", dir=latents.output_dir) as work_dir:
            work = Path(work_dir)
            rendered = work / "video.mp4"
            log_path = work / "inference.log"
            command = latents.command + ["--video_out_path", str(rendered), "--temp_dir", str(work / "inference")]
            try:
                with log_path.open("w", encoding="utf-8") as log:
                    completed = subprocess.run(
                        command,
                        cwd=latents.repo_path,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=latents.timeout,
                        check=False,
                    )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"LatentSync inference timed out after {latents.timeout:g} seconds.") from exc
            if completed.returncode != 0:
                with log_path.open(encoding="utf-8", errors="replace") as log:
                    detail = "".join(deque(log, maxlen=20)).strip()
                raise RuntimeError(
                    f"LatentSync inference failed with exit code {completed.returncode}."
                    + (f"\nRecent output:\n{detail}" if detail else "")
                )
            if not rendered.is_file() or rendered.stat().st_size == 0:
                raise RuntimeError("LatentSync inference did not produce an MP4 file.")

            fps = latents.config.get("fps")
            vformat = latents.config.get("vformat", "mp4")
            if fps is not None or vformat != "mp4":
                encoded = work / f"encoded.{vformat}"
                try:
                    width, height, num_frames = transcode_video(
                        rendered, encoded, fps=fps, vformat=vformat, alpha_source=conditions["video"],
                    )
                except (MediaError, ValueError) as exc:
                    raise RuntimeError(f"LatentSync output encoding failed: {exc}") from exc
                rendered = encoded
            else:
                width, height, num_frames = probe_video_file(rendered)
            output = latents.output_dir / f"latentsync-{uuid4().hex}.{vformat}"
            rendered.replace(output)
        return Artifact(
            kind="video", path=str(output), mime=VIDEO_FORMATS[vformat].mime, width=width, height=height, num_frames=num_frames,
        )

    def decode(self, latents: Artifact) -> Artifact:
        return latents

    def export(self, raw: Artifact, req: GenerateRequest) -> list[Artifact]:
        return [raw]

    def resolve_run_config(self, req: GenerateRequest, conditions: Any, latents: LatentSyncLaunch) -> dict[str, Any]:
        return latents.config

    @staticmethod
    def _repo_path(repo: Path, setting: str, default: str) -> Path:
        # Keep the virtualenv Python's symlink path so it finds pyvenv.cfg.
        return repo / Path(os.environ.get(setting) or default).expanduser()
