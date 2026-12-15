"""Deployment pieces: basic auth, host report, Ollama threads, Railway config files."""

import base64
import json
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from core.auth import credentials_ok, make_auth_check            # noqa: E402
from core import host                                             # noqa: E402


def _basic(user, pw):
    return "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()


# ── basic auth ────────────────────────────────────────────────────────────────

def test_credentials_ok():
    assert credentials_ok(_basic("op", "s3cr:et"), "op", "s3cr:et")   # ':' allowed in the password
    assert not credentials_ok(_basic("op", "wrong"), "op", "s3cr:et")
    assert not credentials_ok(_basic("other", "s3cr:et"), "op", "s3cr:et")
    assert not credentials_ok(None, "op", "x")
    assert not credentials_ok("Bearer abc", "op", "x")
    assert not credentials_ok("Basic !!!notbase64", "op", "x")
    assert not credentials_ok("Basic " + base64.b64encode(b"nocolon").decode(), "op", "x")


def test_auth_off_without_both_settings():
    assert make_auth_check("", "") is None
    assert make_auth_check("op", "") is None
    assert make_auth_check("", "pw") is None


def test_auth_beforeware_in_fasthtml_app():
    from fasthtml.common import fast_app, Beforeware
    from starlette.responses import PlainTextResponse
    from starlette.testclient import TestClient

    app, rt = fast_app(before=Beforeware(make_auth_check("op", "pw")))

    @rt("/")
    def index():
        return PlainTextResponse("home")

    @rt("/healthz")
    def healthz():
        return PlainTextResponse("ok")

    c = TestClient(app)
    r = c.get("/")
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Basic")
    assert c.get("/", headers={"Authorization": _basic("op", "bad")}).status_code == 401
    r = c.get("/", headers={"Authorization": _basic("op", "pw")})
    assert r.status_code == 200 and r.text == "home"
    assert c.get("/healthz").text == "ok"                   # health check needs no credentials


# ── host report ───────────────────────────────────────────────────────────────

def test_cgroup_parsing():
    assert host.cgroup_cpus("800000 100000\n") == 8.0
    assert host.cgroup_cpus("max 100000\n") is None
    assert host.cgroup_memory_gb("8000000000\n") == 8.0
    assert host.cgroup_memory_gb("max\n") is None


def test_bf16_flags():
    assert host.cpu_has_fast_bf16({"avx512f", "amx_bf16"})
    assert host.cpu_has_fast_bf16({"avx512_bf16"})
    assert not host.cpu_has_fast_bf16({"avx512f", "avx2"})


def test_host_summary_is_one_line():
    s = host.host_summary()
    assert "\n" not in s and "vCPU" in s and "bf16" in s


# ── Ollama threads ────────────────────────────────────────────────────────────

def test_ollama_load_options():
    from ai import intent
    s = intent.settings
    with mock.patch.object(s, "INTENT_OLLAMA_THREADS", 0), mock.patch.object(s, "INTENT_OLLAMA_USE_MMAP", None):
        assert intent._ollama_load_options() == {}
    with mock.patch.object(s, "INTENT_OLLAMA_THREADS", 4), mock.patch.object(s, "INTENT_OLLAMA_USE_MMAP", True):
        assert intent._ollama_load_options() == {"num_thread": 4, "use_mmap": True}


# ── Railway config files ──────────────────────────────────────────────────────

def _json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def test_build_config():
    # Service settings (build/start commands, healthcheck, limits) live in Railway itself,
    # set through its API: railway.json is deprecated and new services cannot use it.
    rp = _json("railpack.json")
    assert "ffmpeg" in rp["deploy"]["aptPackages"]
    assert "libimage-exiftool-perl" in rp["deploy"]["aptPackages"]   # telemetry fallback
    assert "git" in rp["buildAptPackages"]                           # CLIP is a git requirement
    assert rp["packages"]["python"] == "3.12"
    assert (ROOT / "deploy/ollama/Dockerfile").is_file()
    assert not (ROOT / "railway.json").exists()


def test_paths_used_by_configs_exist():
    for rel in ("deploy/prefetch_models.py", "tools/railway_bench.py", "src/main.py", "deploy/Dockerfile"):
        assert (ROOT / rel).is_file(), rel


def test_healthz_route_and_auth_wired_in_main():
    src = (ROOT / "src/main.py").read_text(encoding="utf-8")
    assert '@rt("/healthz")' in src
    assert "before=Beforeware(_auth_check)" in src
    assert "secret_key=settings.SESSION_SECRET" in src


# ── re-sharded model lookup ───────────────────────────────────────────────────

def test_local_model_path_prefers_resharded_copy(tmp_path):
    from ai import detectors
    with mock.patch.object(detectors, "SHARDED_DIR", tmp_path):
        assert detectors.local_model_path("Qwen/Qwen3-VL-2B-Instruct") == "Qwen/Qwen3-VL-2B-Instruct"
        d = tmp_path / "Qwen--Qwen3-VL-2B-Instruct"
        d.mkdir()
        assert detectors.local_model_path("Qwen/Qwen3-VL-2B-Instruct") == "Qwen/Qwen3-VL-2B-Instruct"  # no index yet
        (d / "model.safetensors.index.json").write_text("{}")
        assert detectors.local_model_path("Qwen/Qwen3-VL-2B-Instruct") == str(d)


# ── motion backlog (navbar "Analysing…" until motion has caught up) ───────────

def test_motion_worker_backlog(tmp_path):
    from core.motion_shim import MotionDetectionWorker
    w = MotionDetectionWorker()
    assert w.backlog() == 0                              # not running
    seg = tmp_path / "live_segments"
    seg.mkdir()
    for i in range(3):
        (seg / f"seg_{i:05d}.mp4").write_bytes(b"x")
    w._running, w._segments_dir = True, seg              # as start() leaves them, without the thread
    assert w.backlog() == 3
    w._done_segs.update({"seg_00000.mp4", "seg_00001.mp4"})
    assert w.backlog() == 1
    w._done_segs.add("seg_00002.mp4")
    assert w.backlog() == 0


def test_fetch_inputs_copies_repo_sidecars(tmp_path):
    import importlib.util, json
    spec = importlib.util.spec_from_file_location("fetch_inputs", ROOT / "deploy" / "fetch_inputs.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    src = tmp_path / "src"; src.mkdir(); dst = tmp_path / "dst"; dst.mkdir()
    (src / "clip.camera.json").write_text('{"sensor_w_mm": 27.3375, "focal_mm": 24.0}')
    assert m.copy_sidecars(dst, src) == 1
    assert json.loads((dst / "clip.camera.json").read_text())["focal_mm"] == 24.0
    # the shipped ActiveTrack sidecar matches drongo's crop of a 1920-px overlay video
    cam = json.loads((m.REPO_INPUTS / "dji_overlay_activetrack.camera.json").read_text())
    assert cam["sensor_w_mm"] == round(36.0 * 1458 / 1920, 4) and cam["focal_mm"] == 24.0
