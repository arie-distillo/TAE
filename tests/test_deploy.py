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

def test_ollama_thread_options():
    from ai import intent
    with mock.patch.object(intent.settings, "INTENT_OLLAMA_THREADS", 0):
        assert intent._ollama_thread_options() == {}
    with mock.patch.object(intent.settings, "INTENT_OLLAMA_THREADS", 4):
        assert intent._ollama_thread_options() == {"num_thread": 4}


# ── Railway config files ──────────────────────────────────────────────────────

def _json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def test_railway_configs():
    tae = _json("railway.json")
    assert tae["build"]["builder"] == "RAILPACK"
    assert tae["build"]["buildCommand"] == "python deploy/prefetch_models.py"
    assert tae["deploy"]["startCommand"] == "cd src && python main.py"
    assert tae["deploy"]["healthcheckPath"] == "/healthz"
    assert tae["deploy"]["numReplicas"] == 1                 # in-process state: never more

    bench = _json("deploy/bench/railway.json")
    assert "tools/railway_bench.py" in bench["deploy"]["startCommand"]
    assert bench["build"]["buildCommand"] == tae["build"]["buildCommand"]

    ollama = _json("deploy/ollama/railway.json")
    assert ollama["build"]["builder"] == "DOCKERFILE"
    assert (ROOT / "deploy/ollama/Dockerfile").is_file()

    rp = _json("railpack.json")
    assert "ffmpeg" in rp["deploy"]["aptPackages"]
    assert "libimage-exiftool-perl" in rp["deploy"]["aptPackages"]   # telemetry fallback
    assert "git" in rp["buildAptPackages"]                           # CLIP is a git requirement


def test_paths_used_by_configs_exist():
    for rel in ("deploy/prefetch_models.py", "tools/railway_bench.py", "src/main.py"):
        assert (ROOT / rel).is_file(), rel


def test_healthz_route_and_auth_wired_in_main():
    src = (ROOT / "src/main.py").read_text(encoding="utf-8")
    assert '@rt("/healthz")' in src
    assert "before=Beforeware(_auth_check)" in src
    assert "secret_key=settings.SESSION_SECRET" in src
