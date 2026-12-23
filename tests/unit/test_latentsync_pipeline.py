from argparse import ArgumentParser
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from omnirt import generate, validate
from omnirt.backends.cpu_stub import CpuStubBackend
from omnirt.cli.main import add_request_arguments, request_from_args
from omnirt.core.media import save_video_frames
from omnirt.requests import audio2video


class FakeCudaBackend(CpuStubBackend):
    name = "cuda"
    device_name = "cuda"


@pytest.fixture
def latentsync_request(tmp_path, monkeypatch):
    monkeypatch.setattr("omnirt.backends.CudaBackend", FakeCudaBackend)
    repo = tmp_path / "LatentSync checkout"
    script = repo / "scripts" / "inference.py"
    script.parent.mkdir(parents=True)
    (repo / "unet.yaml").touch()
    (repo / "unet.pt").touch()
    (repo / "model files").mkdir()
    python = repo / "model venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(Path(sys.executable))
    monkeypatch.setenv("OMNIRT_LATENTSYNC_REPO_PATH", str(repo))
    monkeypatch.setenv("OMNIRT_LATENTSYNC_PYTHON_EXECUTABLE", "model venv/bin/python")
    monkeypatch.setenv("OMNIRT_LATENTSYNC_UNET_CONFIG", "unet.yaml")
    monkeypatch.setenv("OMNIRT_LATENTSYNC_CHECKPOINT", "unet.pt")
    monkeypatch.setenv("OMNIRT_LATENTSYNC_MODEL_DIR", "model files")
    monkeypatch.delenv("OMNIRT_LATENTSYNC_TIMEOUT", raising=False)

    video = tmp_path / "template video.mp4"
    audio = tmp_path / "driving audio.wav"
    save_video_frames(video, np.zeros((2, 16, 16, 3), dtype=np.uint8), fps=25)
    audio.write_bytes(b"driving audio")
    script.write_text(
        """import argparse
from pathlib import Path
import shutil
import sys

parser = argparse.ArgumentParser()
for key in ('unet_config_path', 'inference_ckpt_path', 'model_dir', 'video_path', 'audio_path',
            'inference_steps', 'guidance_scale', 'seed', 'video_out_path', 'temp_dir'):
    parser.add_argument('--' + key, required=True)
args = parser.parse_args()
repo = Path.cwd()
assert Path(sys.executable) == repo / 'model venv/bin/python'
assert Path(args.unet_config_path) == repo / 'unet.yaml'
assert Path(args.inference_ckpt_path) == repo / 'unet.pt'
assert Path(args.model_dir) == repo / 'model files'
assert Path(args.audio_path).read_bytes() == b'driving audio'
assert (args.inference_steps, args.guidance_scale, args.seed) == ('4', '1.7', '123')
assert Path(args.temp_dir).parent == Path(args.video_out_path).parent
Path(args.temp_dir).mkdir()
shutil.copyfile(args.video_path, args.video_out_path)
""",
        encoding="utf-8",
    )
    request = audio2video(
        model="latentsync",
        video=str(video),
        audio=str(audio),
        backend="cuda",
        output_dir=str(tmp_path / "output files"),
        num_inference_steps=4,
        guidance_scale=1.7,
        seed=123,
    )
    return request, script


def test_latentsync_generates_mp4_through_registered_subprocess(latentsync_request):
    request, _ = latentsync_request
    result = generate(request)

    assert result.metadata.execution_mode == "subprocess"
    assert result.metadata.config_resolved["num_inference_steps"] == 4
    (artifact,) = result.outputs
    assert (artifact.kind, artifact.mime, artifact.width, artifact.height, artifact.num_frames) == (
        "video", "video/mp4", 16, 16, 2,
    )
    path = Path(artifact.path)
    assert path.read_bytes() == Path(request.inputs["video"]).read_bytes()
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(
    ("code", "error"),
    [
        (
            "from pathlib import Path\n"
            "import sys\n"
            "output = Path(sys.argv[sys.argv.index('--video_out_path') + 1])\n"
            "output.write_bytes(b'partial')\n"
            "raise SystemExit('test failure')\n",
            "test failure",
        ),
        ("pass", "did not produce an MP4"),
    ],
)
def test_latentsync_does_not_publish_partial_or_missing_output(latentsync_request, code, error):
    request, script = latentsync_request
    script.write_text(code, encoding="utf-8")

    with pytest.raises(RuntimeError, match=error):
        generate(request)

    assert not list(Path(request.config["output_dir"]).iterdir())


def test_latentsync_cli_accepts_video_and_validation_reports_missing_file(tmp_path):
    audio = tmp_path / "voice.wav"
    audio.touch()
    parser = ArgumentParser()
    add_request_arguments(parser)
    args = parser.parse_args([
        "--task", "audio2video", "--model", "latentsync", "--video", str(tmp_path / "missing.mp4"),
        "--audio", str(audio), "--backend", "cpu-stub",
    ])
    request = request_from_args(args, parser)

    assert request.inputs == {"video": str(tmp_path / "missing.mp4"), "audio": str(audio)}
    validation = validate(request)
    assert not validation.ok
    assert "Input video does not exist locally" in validation.format_errors()


def test_latentsync_async_http_job_returns_mp4_artifact(latentsync_request):
    testclient = pytest.importorskip("fastapi.testclient")
    from omnirt.server import create_app

    request, _ = latentsync_request
    with testclient.TestClient(create_app()) as client:
        response = client.post("/v1/generate", json={**request.to_dict(), "async_run": True})
        assert response.status_code == 200
        job_id = response.json()["id"]
        deadline = time.monotonic() + 5
        while True:
            job = client.get(f"/v1/jobs/{job_id}").json()
            if job["state"] in {"succeeded", "failed", "cancelled"} or time.monotonic() >= deadline:
                break
            time.sleep(0.02)

    assert job["state"] == "succeeded", job
    assert job["result"]["outputs"][0]["mime"] == "video/mp4"
    assert Path(job["result"]["outputs"][0]["path"]).is_file()


@pytest.mark.parametrize(("vformat", "fps", "mime"), [
    ("mp4", 24, "video/mp4"),
    ("mkv", 50, "video/x-matroska"),
    ("mov", 30, "video/quicktime"),
])
def test_livetalk_latentsync_http_accepts_timeline_and_downloads_video(
    latentsync_request, tmp_path, monkeypatch, vformat, fps, mime,
):
    import json
    import shutil
    import sqlite3
    import subprocess
    from uuid import uuid4

    from imageio_ffmpeg import get_ffmpeg_exe

    testclient = pytest.importorskip("fastapi.testclient")
    av = pytest.importorskip("av")
    from omnirt.media.video import frame_has_alpha, write_video
    from omnirt.server import create_app

    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg and ffprobe are required by the LiveTalk media pipeline")
    _, script = latentsync_request
    script.write_text(
        """import json
from pathlib import Path
import subprocess
import sys
import wave
from imageio_ffmpeg import get_ffmpeg_exe

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
with wave.open(args['--audio_path'], 'rb') as driving:
    assert (driving.getnchannels(), driving.getsampwidth(), driving.getframerate()) == (1, 2, 16000)
    audio_samples = driving.getnframes()
    assert audio_samples in (12160, 16000)
    assert any(driving.readframes(9600))
    assert driving.readframes(audio_samples - 9600) == bytes(2 * (audio_samples - 9600))
video_path = Path(args['--video_path'])
assert video_path.suffix == "." + __FORMAT__
template = json.loads(subprocess.check_output([
    "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
    "-show_entries", "stream=codec_name,nb_read_frames,pix_fmt", "-of", "json", str(video_path),
], text=True))["streams"][0]
assert template["codec_name"] == __CODEC__
assert template["nb_read_frames"] == str(audio_samples // 640)
assert ("a" in template["pix_fmt"]) == (__FORMAT__ != "mp4")
subprocess.run([
    get_ffmpeg_exe(), '-v', 'error', '-i', args['--video_path'], '-i', args['--audio_path'],
    '-vf', 'drawbox=x=14:y=14:w=4:h=4:color=green:t=fill',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', args['--video_out_path'],
], check=True)
""".replace("__FORMAT__", repr(vformat)).replace(
            "__CODEC__", repr({"mp4": "h264", "mkv": "ffv1", "mov": "prores"}[vformat]),
        ),
        encoding="utf-8",
    )
    root = tmp_path / "shared media"
    root.mkdir()
    save_video_frames(root / "avatar.mp4", np.zeros((5, 16, 16, 3), dtype=np.uint8), fps=25)
    red = np.zeros((25, 18, 38, 4), dtype=np.uint8)
    red[:, :, :, 0] = 255
    red[:, :, :, 3] = 224
    red[:10, :, :19, 3] = 64
    red[10:, :, :19, 3] = 160
    write_video(
        root / "motion.mov",
        (av.VideoFrame.from_ndarray(frame, format="rgba") for frame in red),
        fps=25, resolution=(38, 18), vformat="mov", preserve_alpha=True,
    )
    subprocess.run([
        get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=0.6",
        "-ar", "16000", str(root / "drive.wav"),
    ], check=True)
    avatar_id, audio_id, motion_id, other_motion_id = (uuid4() for _ in range(4))
    database = tmp_path / "db.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.executescript("""
            CREATE TABLE digital_human_avatar (id TEXT, video_file TEXT, status INTEGER);
            CREATE TABLE digital_human_audio (id TEXT, audio_file TEXT, status INTEGER);
            CREATE TABLE digital_human_framesequence
                (id TEXT, avatar_id TEXT, video_file TEXT, status INTEGER, isstatic INTEGER);
        """)
        connection.execute("INSERT INTO digital_human_avatar VALUES (?, 'avatar.mp4', 1)", (avatar_id.hex,))
        connection.execute("INSERT INTO digital_human_audio VALUES (?, 'drive.wav', 1)", (str(audio_id),))
        connection.executemany(
            "INSERT INTO digital_human_framesequence VALUES (?, ?, 'motion.mov', 1, 0)",
            [(motion_id.hex, avatar_id.hex), (other_motion_id.hex, uuid4().hex)],
        )
    monkeypatch.setenv("OMNIRT_LIVETALK_SQLITE_PATH", str(database))
    monkeypatch.setenv("OMNIRT_LIVETALK_MEDIA_ROOT", str(root))
    monkeypatch.setenv("OMNIRT_LATENTSYNC_VIDEO_OUTPUT_DIR", str(tmp_path / "videos"))

    clip = {
        "kind": "video", "source": {"id": str(motion_id)}, "track": 1, "start": 0.25, "duration": 0.5,
        "source_start": 0.2, "source_end": 0.45, "playback_rate": 0.5,
    }
    timeline = {
        "version": 1, "resolution": {"width": 32, "height": 32}, "fps": fps, "duration": 1.2,
        "clips": [{"kind": "audio", "source": {"id": "already-mixed"}}, clip],
    }
    body = {
        "avatar_id": str(avatar_id), "audio_id": str(audio_id),
        "model_name": "latentsync", "vformat": vformat, "fps": fps,
    }
    route = "/v1/audio2video/latentsync"
    with testclient.TestClient(create_app()) as client:
        missing = client.post(route, json={**body, "timeline": {
            **timeline, "clips": [{**clip, "source": {"id": str(other_motion_id)}}],
        }})
        assert missing.status_code == 404
        assert client.get(f"{route}/stream", params={"video_id": str(uuid4())}).status_code == 404
        assert client.post(route, json={**body, "vscript": "{"}).status_code == 422
        vscript = json.dumps([{"id": str(motion_id), "startTime": 0.25, "duration": 0.5}])
        # Like LiveTalk, timeline takes precedence over the separate legacy script.
        response = client.post(route, json={**body, "timeline": json.dumps(timeline), "vscript": vscript})
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["duration"] == pytest.approx(0.76, abs=0.04)
        downloaded = client.get(data["video_file"])
        assert downloaded.status_code == 200
        assert downloaded.headers["content-type"] == mime
        assert f'{data["id"]}.{vformat}' in downloaded.headers["content-disposition"]
        if vformat == "mp4":
            legacy = client.post(route, json={
                **body, "vscript": json.dumps([
                    {"id": str(motion_id), "startTime": 0.25, "duration": 0.25, "scale_duration": 0.75},
                ]),
            })
            assert legacy.status_code == 200, legacy.text
            assert legacy.json()["data"]["duration"] == pytest.approx(1.0, abs=0.04)

    result = tmp_path / f"downloaded.{vformat}"
    result.write_bytes(downloaded.content)
    metadata = json.loads(subprocess.check_output([
        ffprobe, "-v", "error", "-show_streams", "-of", "json", str(result),
    ], text=True))["streams"]
    assert {stream["codec_type"] for stream in metadata} == {"video", "audio"}
    video = next(stream for stream in metadata if stream["codec_type"] == "video")
    assert (video["width"], video["height"], video["r_frame_rate"]) == (32, 32, f"{fps}/1")
    with av.open(str(result)) as exported:
        frames = list(exported.decode(video=0))
    assert frame_has_alpha(frames[0]) == (vformat != "mp4")
    assert frames[round(0.1 * fps)].to_ndarray(format="rgb24")[:, :, 0].mean() < 20
    motion = frames[round(0.5 * fps)].to_ndarray(format="rgba")
    assert motion[12:20, :, 0].mean() > 200
    # The green region comes from the opaque inference result, not from the template.
    assert motion[16, 16, 1] > 100
    assert motion[16, 16, 0] < 30
    assert motion[:4, :, 0].mean() < 20
    assert motion[-4:, :, 0].mean() < 20
    if vformat != "mp4":
        assert int(motion[2, 8, 3]) <= 2
        # ProRes encoding and RGBA conversion can round intermediate alpha levels.
        assert int(motion[16, 8, 3]) == pytest.approx(64, abs=4)
        assert int(motion[16, 24, 3]) == pytest.approx(224, abs=4)
        later = frames[round(0.7 * fps)].to_ndarray(format="rgba")
        assert int(later[16, 8, 3]) == pytest.approx(160, abs=4)
