# 数字人（audio2video / talking head）

给一张人脸 portrait + 一段音频，生成口型、头部动作或长时数字人动画对齐的 MP4。OmniRT 通过 `soulx-flashtalk-14b`、`soulx-flashhead-1.3b` 和 `soulx-liveact-14b` 支持这一任务面。

## 最小示例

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

## 关键参数

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `image` | `str` | **必填** | 人脸 portrait 路径 |
| `audio` | `str` | **必填** | 音频路径（推荐 `.wav`；支持 ffmpeg 能解的格式） |
| `prompt` | `str?` | `None` | 可选提示（表情 / 情绪） |
| `preset` | `fast`/`balanced`/`quality`/`low-vram` | `balanced` | 见 [预设](../features/presets.md) |
| `fps` | `int?` | 模型默认 | 输出帧率 |
| `repo_path` | `str?` | 配置项 | 外部仓库 checkout 路径；也可通过 `OMNIRT_FLASHTALK_REPO_PATH` / `OMNIRT_FLASHHEAD_REPO_PATH` 或 YAML 配置提供 |
| `ckpt_dir` | `str?` | 配置项 | 权重目录，支持相对 `repo_path` 的路径 |
| `wav2vec_dir` | `str?` | 配置项 | wav2vec 权重目录 |
| `model_type` | `pro`/`lite` | `pro` | FlashHead 模型类型 |
| `sample_steps` | `int?` | `2` | FlashHead 采样步数覆盖，对应 `FLASHHEAD_SAMPLE_STEPS` |
| `vae_2d_split` | `bool` | `true` | FlashHead 910B 质量档默认 VAE split 策略 |
| `latent_carry` | `bool` | `false` | FlashHead 实验极速模式；可能引入风格漂移 |

## 支持模型

| 模型 | 输入 | 输出 | 显存 |
|---|---|---|---|
| `soulx-flashtalk-14b` | portrait + audio | MP4 | ≥ 20 GB |
| `soulx-flashhead-1.3b` | portrait + audio | MP4 | ≥ 48 GB aggregate |
| `soulx-liveact-14b` | portrait + audio | MP4 | 4 卡 Ascend 910B 推荐 |

!!! info "SoulX 数字人模型是 script-backed 模型"
    当前 `soulx-flashtalk-14b`、`soulx-flashhead-1.3b` 与 `soulx-liveact-14b` 都需要独立模型后端环境、外部 SoulX 仓库 checkout、模型权重目录和 wav2vec 目录。OmniRT 自身保持轻量框架环境，模型后端准备脚本放在 `model_backends/` 下。

## LatentSync 离线口型同步

`latentsync` 接收模板视频和驱动音频，生成带同步音轨的 MP4。OmniRT 在独立的 LatentSync Python 环境中调用 checkout 的 `scripts.inference`。推理环境需要 CUDA、LatentSync 的依赖和配套权重。对于以 25 fps 读取模板帧的本地 checkout，使用 25 fps 模板可以保持原来的动作速度。

```bash
export OMNIRT_LATENTSYNC_REPO_PATH=/path/to/LatentSync
export OMNIRT_LATENTSYNC_PYTHON_EXECUTABLE=.venv/bin/python
export OMNIRT_LATENTSYNC_UNET_CONFIG=configs/unet/stage2_512.yaml
export OMNIRT_LATENTSYNC_CHECKPOINT=checkpoints/LatentSync-1.6/latentsync_unet.pt
export OMNIRT_LATENTSYNC_MODEL_DIR=checkpoints

omnirt generate --task audio2video --model latentsync --backend cuda \
  --video inputs/template.mp4 --audio inputs/speech.wav --output-dir outputs
```

相对路径基于 LatentSync checkout 解析。UNet 配置和 checkpoint 要用同一版本。上例将 1.6 UNet 放在版本子目录，OmniRT 的 checkpoint 默认路径是 `checkpoints/latentsync_unet.pt`。

使用支持 `--model_dir` 的本地 checkout 时，`OMNIRT_LATENTSYNC_MODEL_DIR` 指向辅助权重目录，目录布局如下。

```text
checkpoints/
├── whisper/tiny.pt
├── stabilityai/sd-vae-ft-mse/
├── yolo11n-pose.pt
└── auxiliary/models/buffalo_l/
```

`stage2_512.yaml` 的 `cross_attention_dim` 为 384，对应 `whisper/tiny.pt`。`cross_attention_dim` 为 768 的配置使用 `whisper/small.pt`。若用 HTTP 提交任务，把这些变量配置到 `omnirt serve` 进程。`OMNIRT_LATENTSYNC_TIMEOUT` 可设置每次推理的超时秒数。

Python 使用 `audio2video(model="latentsync", video="inputs/template.mp4", audio="inputs/speech.wav", backend="cuda")` 构造请求。HTTP 使用 `POST /v1/generate`，传入 `task: audio2video`、`model: latentsync` 和 `inputs.video`、`inputs.audio`。设置 `async_run: true` 后用返回的 `id` 查询 `GET /v1/jobs/{id}`。素材路径由运行推理的进程读取。

### LiveTalk 视频接口兼容

`omnirt serve` 提供 `POST /v1/audio2video/latentsync`。它同步接收 OpenTalking 调用 LiveTalk `video/create` 时使用的 JSON 字段，返回 `data.id`、`data.video_file` 和以秒为单位的 `data.duration`。随后可用 `GET /v1/audio2video/latentsync/stream?video_id=<id>` 下载成品。

在 OmniRT 服务的 Python 环境里安装 `timeline` 扩展依赖以启用 PyAV，并配置 LiveTalk 的 SQLite 和共享素材目录。

```bash
pip install -e '.[server,timeline]'
export OMNIRT_LIVETALK_SQLITE_PATH=/path/to/livetalk/data/db.sqlite3
export OMNIRT_LIVETALK_MEDIA_ROOT=/path/to/livetalk/data
export OMNIRT_LATENTSYNC_VIDEO_OUTPUT_DIR=/path/to/omnirt/videos
omnirt serve --host 0.0.0.0 --port 9000
```

`avatar_id` 和 `audio_id` 使用 LiveTalk 已有记录的 UUID。OmniRT 以只读方式查询数据库，读取共享目录里的源文件。输出目录默认为 `outputs/latentsync-compat`。配置了 OmniRT API Key 时，创建和下载请求都应发送 `X-API-Key` 或 Bearer Token。

```bash
curl -fsS http://127.0.0.1:9000/v1/audio2video/latentsync \
  -H 'Content-Type: application/json' \
  -d '{"avatar_id":"<avatar-uuid>","audio_id":"<audio-uuid>","model_name":"latentsync","vformat":"mp4","fps":24}'

curl -fsS 'http://127.0.0.1:9000/v1/audio2video/latentsync/stream?video_id=<id>' -o video.mp4
```

- `vformat` 支持 `mp4`、`mkv` 和 `mov`，默认 `mp4`。输出帧率支持 24、25、30 和 50 fps，默认 25 fps，也可从 `timeline.fps` 读取。
- `timeline` 支持版本 1 的 JSON 字符串或对象，控制动作轨道、裁剪、变速和画布尺寸。有时间线时优先使用时间线。只传 `vscript` 时，按动作的 `id`、`startTime`、`duration` 和可选的 `scale_duration` 排程。
- 模板时长取 `audio_id` 对应的混合音频和最后一个动作结束时间中的较大值，并向上对齐到 25 fps 的整帧。音频较短时补静音，画面较短时用静态素材或形象源视频补帧。如果没有这两类素材，音频尾段保持最后一帧画面。
- 模板优先沿用实际参与时间线的 MOV 素材格式。规格一致的 ProRes MOV 直接复制选中的压缩帧，只调整时间戳，保留源尺寸和透明通道。兼容的 H.264 素材按原 YUV 像素格式无损编码。素材尺寸不一致时，按时间线画布合成。
- `vformat` 控制最终成片。MP4 使用 H.264 4:2:0，忽略 alpha 通道。如果 LatentSync 的中间结果丢失 alpha，OmniRT 会按输出帧率将模板的 alpha 合回 MKV 或 MOV 成片。

其他模型也可以直接调用 `omnirt.media.timeline.render_timeline`，传入已解析的视频路径、动作片段和可选的混合音频。PyAV 将 MP4 编码为 H.264、MKV 编码为 FFV1、MOV 编码为 ProRes 422 HQ。Python API 省略 `vformat` 时按目标文件后缀选择格式。传入混合音频时，取音频时长和动作结束时间里的较大值。未传音频时，按时间线长度和动作结束时间渲染。

## 实时 WebSocket 接入

上面的 `generate` / HTTP 示例适合离线生成 MP4。如果要把 OmniRT 作为实时数字人模型服务接到 [OpenTalking](https://github.com/zyairehhh/opentalking) 等前端，先准备 FlashTalk 模型后端，再启动 FlashTalk 兼容 WebSocket：

```bash
omnirt runtime install flashtalk --device ascend
bash scripts/start_flashtalk_ws.sh
```

完整配置和启动前检查见 [FlashTalk 兼容 WebSocket](../serving/flashtalk_ws.md)。OpenTalking 侧保持 `OPENTALKING_FLASHTALK_MODE=remote`，并把 `OPENTALKING_FLASHTALK_WS_URL` 指向 OmniRT 服务即可。

## FlashHead Ascend 推荐配置

`soulx-flashhead-1.3b` 参考 910B 适配记录，默认采用质量优先配置：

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

## LiveAct Ascend 推荐配置

`soulx-liveact-14b` 使用外部 SoulX-LiveAct checkout 的 `generate.py`。Ascend 上默认设置 `PLATFORM=ascend_npu`，默认会先用单张 NPU 运行 `prepare_text_cache.py`，再启动 4 卡推理；显式多卡时可用 `--text-cache-visible-devices 2 --visible-devices 2,3,4,5` 固定为 1 卡 T5 + 4 卡推理。快速 smoke 可加 `--sample-steps 1`。若使用 LightVAE，请同时设置 `--vae-path models/vae/lightvaew2_1.pth --use-lightvae --use-cache-vae`，并预热 `--condition-cache-dir`。

## 错误与排查

!!! warning

    - **音频采样率不匹配** — SoulX 数字人模型通常要求 16 kHz 单声道；非此格式会自动 resample，但过长音频会放大误差
    - **portrait 对齐差** — 正面、上半身、眼睛可见效果最好
    - **外部仓库克隆失败** — 在国内网络下走 `GHPROXY` 或离线提供 `repo_path`
    - **FlashHead 输出风格漂移** — 先保持 `latent_carry=false`；该模式虽快，但适合作为实验开关而不是默认展示档
    - **Ascend 上速度显著低于 CUDA** — 检查 `FLASHHEAD_NPU_FUSION_ATTENTION`、`visible_devices`、CANN 环境和外部仓库的 NPU 适配补丁是否生效
    - **LiveAct 启动时报 CUDA 设备不可用** — 确认 `PLATFORM=ascend_npu` 已设置；OmniRT wrapper 默认会设置，但手工运行外部仓库时容易漏掉
    - **LiveAct T5 OOM** — 优先使用默认的单卡 NPU text context cache；显式设置 `--text-cache-visible-devices`，并避免让 T5 和 4 卡主推理同时加载
