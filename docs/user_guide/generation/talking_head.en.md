# Talking Head (audio2video)

Given a face portrait plus an audio clip, produce an MP4 where lips, head motion, or long-form avatar animation are aligned to the speech. OmniRT supports this task via `soulx-flashtalk-14b`, `soulx-flashhead-1.3b`, and `soulx-liveact-14b`.

## Minimal example

=== "Python"

    ```python
    from omnirt import generate
    from omnirt.requests import audio2video

    result = generate(audio2video(
        model="soulx-flashtalk-14b",
        image="inputs/portrait.png",
        audio="inputs/speech.wav",
        preset="balanced",
    ))
    ```

=== "CLI"

    ```bash
    omnirt generate \
      --task audio2video \
      --model soulx-flashtalk-14b \
      --image inputs/portrait.png \
      --audio inputs/speech.wav \
      --preset balanced
    ```

=== "HTTP"

    ```bash
    curl -sS http://localhost:8000/v1/generate \
      -H 'Content-Type: application/json' \
      -d '{
        "task": "audio2video",
        "model": "soulx-flashtalk-14b",
        "inputs": {
          "image": "inputs/portrait.png",
          "audio": "inputs/speech.wav"
        },
        "config": {"preset": "balanced"}
      }'
    ```

## Key parameters

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `image` | `str` | **required** | path to the face portrait |
| `audio` | `str` | **required** | audio path (prefer `.wav`; any ffmpeg-decodable format works) |
| `prompt` | `str?` | `None` | optional hint (expression / emotion) |
| `preset` | `fast`/`balanced`/`quality`/`low-vram` | `balanced` | see [Presets](../features/presets.md) |
| `fps` | `int?` | model default | output frame rate |
| `repo_path` | `str?` | config | external repo checkout path; can also come from `OMNIRT_FLASHTALK_REPO_PATH` / `OMNIRT_FLASHHEAD_REPO_PATH` or YAML config |
| `ckpt_dir` | `str?` | config | checkpoint directory, absolute or relative to `repo_path` |
| `wav2vec_dir` | `str?` | config | wav2vec checkpoint directory |
| `model_type` | `pro`/`lite` | `pro` | FlashHead model type |
| `sample_steps` | `int?` | `2` | FlashHead sample-step override, passed through `FLASHHEAD_SAMPLE_STEPS` |
| `vae_2d_split` | `bool` | `true` | FlashHead 910B quality-profile VAE split strategy |
| `latent_carry` | `bool` | `false` | FlashHead experimental fastest mode; may cause style drift |

## Supported models

| Model | Inputs | Output | VRAM |
|---|---|---|---|
| `soulx-flashtalk-14b` | portrait + audio | MP4 | ≥ 20 GB |
| `soulx-flashhead-1.3b` | portrait + audio | MP4 | ≥ 48 GB aggregate |
| `soulx-liveact-14b` | portrait + audio | MP4 | 4-card Ascend 910B recommended |

!!! info "SoulX avatar models are script-backed"
    `soulx-flashtalk-14b`, `soulx-flashhead-1.3b`, and `soulx-liveact-14b` require a separate model backend environment, external SoulX checkout, model checkpoint directory, and wav2vec directory. OmniRT itself stays as the lightweight framework environment, while model backend setup scripts live under `model_backends/`.

## Offline lip synchronization with LatentSync

`latentsync` takes a template video and driving audio and returns an MP4 with synchronized audio. OmniRT runs `scripts.inference` from the LatentSync checkout in a dedicated Python environment with CUDA, the LatentSync dependencies, and matching weights. Use a 25 fps template with checkouts that process input frames at 25 fps to preserve motion speed.

```bash
export OMNIRT_LATENTSYNC_REPO_PATH=/path/to/LatentSync
export OMNIRT_LATENTSYNC_PYTHON_EXECUTABLE=.venv/bin/python
export OMNIRT_LATENTSYNC_UNET_CONFIG=configs/unet/stage2_512.yaml
export OMNIRT_LATENTSYNC_CHECKPOINT=checkpoints/LatentSync-1.6/latentsync_unet.pt
export OMNIRT_LATENTSYNC_MODEL_DIR=checkpoints

omnirt generate --task audio2video --model latentsync --backend cuda \
  --video inputs/template.mp4 --audio inputs/speech.wav --output-dir outputs
```

Relative paths resolve from the LatentSync checkout. Match the UNet configuration to the checkpoint version. The example places the 1.6 UNet in a versioned directory. OmniRT defaults to `checkpoints/latentsync_unet.pt` when the checkpoint variable is omitted.

For the local checkout that accepts `--model_dir`, `OMNIRT_LATENTSYNC_MODEL_DIR` points to a directory containing these relative paths.

```text
checkpoints/
├── whisper/tiny.pt
├── stabilityai/sd-vae-ft-mse/
├── yolo11n-pose.pt
└── auxiliary/models/buffalo_l/
```

`stage2_512.yaml` has a `cross_attention_dim` of 384 and uses `whisper/tiny.pt`. Configurations with a `cross_attention_dim` of 768 use `whisper/small.pt`. For HTTP jobs, set the variables in the `omnirt serve` process. `OMNIRT_LATENTSYNC_TIMEOUT` sets the per-run timeout in seconds.

For Python, build the request with `audio2video(model="latentsync", video="inputs/template.mp4", audio="inputs/speech.wav", backend="cuda")`. For HTTP, send `task: audio2video`, `model: latentsync`, `inputs.video`, and `inputs.audio` to `POST /v1/generate`. With `async_run: true`, use the returned `id` to query `GET /v1/jobs/{id}`. The inference process reads both inputs from its filesystem.

### LiveTalk-compatible video API

`omnirt serve` exposes `POST /v1/audio2video/latentsync`. It accepts the JSON fields OpenTalking sends to LiveTalk's `video/create`, waits for the render, and returns `data.id`, `data.video_file`, and `data.duration` in seconds. Use `GET /v1/audio2video/latentsync/stream?video_id=<id>` to download the finished video.

Install the `timeline` extra in the OmniRT service environment to enable PyAV. Set the LatentSync variables above and point OmniRT at the LiveTalk SQLite database and shared media root.

```bash
pip install -e '.[server,timeline]'
export OMNIRT_LIVETALK_SQLITE_PATH=/path/to/livetalk/data/db.sqlite3
export OMNIRT_LIVETALK_MEDIA_ROOT=/path/to/livetalk/data
export OMNIRT_LATENTSYNC_VIDEO_OUTPUT_DIR=/path/to/omnirt/videos
omnirt serve --host 0.0.0.0 --port 9000
```

`avatar_id` and `audio_id` are UUIDs from existing LiveTalk records. OmniRT reads the database in read-only mode and opens the source files from shared storage. The default output directory is `outputs/latentsync-compat`. If the OmniRT API key is enabled, send it as `X-API-Key` or a Bearer token on both requests.

```bash
curl -fsS http://127.0.0.1:9000/v1/audio2video/latentsync \
  -H 'Content-Type: application/json' \
  -d '{"avatar_id":"<avatar-uuid>","audio_id":"<audio-uuid>","model_name":"latentsync","vformat":"mp4","fps":24}'

curl -fsS 'http://127.0.0.1:9000/v1/audio2video/latentsync/stream?video_id=<id>' -o video.mp4
```

- `vformat` accepts `mp4`, `mkv`, and `mov` and defaults to `mp4`. The output frame rate can be 24, 25, 30, or 50 fps. It defaults to 25 fps and can also be set in `timeline.fps`.
- `timeline` accepts a version 1 JSON string or object and controls motion tracks, trims, speed, and canvas size. It takes precedence over `vscript`. With `vscript` alone, OmniRT schedules motions using `id`, `startTime`, `duration`, and optional `scale_duration`.
- The template duration is the longer of the mixed audio referenced by `audio_id` and the scheduled motions. A short audio track is padded with silence. A short video is extended with static footage or the avatar source video. If neither is available, the audio tail holds the last rendered frame. The template runs at 25 fps and rounds up to a whole frame.
- The template uses MOV when the timeline includes MOV footage. For matching ProRes MOV sources, OmniRT copies selected compressed frames and updates their timestamps, retaining the original dimensions and alpha. Compatible H.264 footage is encoded losslessly in its native YUV format. When source dimensions differ, OmniRT fits them to the timeline canvas.
- `vformat` controls the final export. MP4 uses H.264 4:2:0 and drops alpha. If LatentSync drops alpha, OmniRT restores the template matte at the requested frame rate for MKV or MOV exports.

You can also call `omnirt.media.timeline.render_timeline` directly with resolved video paths, motion clips and optional mixed audio. PyAV writes H.264 to MP4, FFV1 to MKV or ProRes 422 HQ to MOV. If you omit `vformat` in the Python API, it uses the output file extension. With mixed audio, the renderer uses the later of the audio and motion endpoints. With no audio, the renderer uses the timeline duration and clip endpoints.

## Realtime WebSocket Integration

The `generate` / HTTP examples above are for offline MP4 generation. To use OmniRT as the realtime avatar model service behind [OpenTalking](https://github.com/zyairehhh/opentalking) or similar frontends, prepare the FlashTalk model backend first, then start the FlashTalk-compatible WebSocket service:

```bash
omnirt runtime install flashtalk --device ascend
bash scripts/start_flashtalk_ws.sh
```

See [FlashTalk-compatible WebSocket](../serving/flashtalk_ws.md) for the full configuration and preflight checks. On the OpenTalking side, keep `OPENTALKING_FLASHTALK_MODE=remote` and point `OPENTALKING_FLASHTALK_WS_URL` at the OmniRT service.

## FlashHead Ascend Recommendation

`soulx-flashhead-1.3b` follows the 910B adaptation note and defaults to the quality-oriented profile:

```bash
omnirt generate \
  --task audio2video \
  --model soulx-flashhead-1.3b \
  --image inputs/portrait.png \
  --audio inputs/speech.wav \
  --backend ascend \
  --repo-path /path/to/SoulX-FlashHead \
  --ckpt-dir models/SoulX-FlashHead-1_3B \
  --wav2vec-dir models/wav2vec2-base-960h \
  --python-executable /path/to/venv/bin/python \
  --ascend-env-script /usr/local/Ascend/ascend-toolkit/set_env.sh \
  --launcher torchrun \
  --nproc-per-node 4 \
  --visible-devices 2,3,4,5 \
  --sample-steps 2 \
  --vae-2d-split \
  --npu-fusion-attention
```

## LiveAct Ascend Recommendation

`soulx-liveact-14b` launches `generate.py` from an external SoulX-LiveAct checkout. The wrapper sets `PLATFORM=ascend_npu` by default, prepares text context with `prepare_text_cache.py` on a single NPU, then launches the 4-card inference job. With explicit placement, use `--text-cache-visible-devices 2 --visible-devices 2,3,4,5` for the 1-card T5 + 4-card inference split. Add `--sample-steps 1` for quick smoke tests. For LightVAE, pair `--vae-path models/vae/lightvaew2_1.pth --use-lightvae --use-cache-vae` and warm `--condition-cache-dir`.

## Troubleshooting

!!! warning

    - **Audio sample-rate mismatch** — SoulX avatar models typically expect 16 kHz mono. Other formats are resampled automatically, but long audio amplifies error.
    - **Poor portrait alignment** — frontal, upper-body, eyes-visible portraits give the best output.
    - **External repo clone fails** — behind the GFW, route through `GHPROXY` or supply an offline `repo_path`.
    - **FlashHead style drift** — keep `latent_carry=false` first; it is an experimental speed knob, not the default display profile.
    - **Ascend much slower than CUDA** — check `FLASHHEAD_NPU_FUSION_ATTENTION`, `visible_devices`, CANN env loading, and whether the external checkout includes the NPU adaptation patches.
    - **LiveAct reports CUDA device unavailable** — confirm `PLATFORM=ascend_npu`; the OmniRT wrapper sets it, but manual external runs often miss it.
    - **LiveAct T5 OOM** — prefer the default single-NPU text-context cache path; set `--text-cache-visible-devices` explicitly and avoid loading T5 inside the 4-card inference process.
