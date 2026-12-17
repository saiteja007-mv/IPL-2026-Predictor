"""End-to-end tests for deploy/oracle/pull.sh against a local fake GitHub (http.server)."""
import functools
import hashlib
import http.server
import io
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "oracle" / "pull.sh"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(
    not (BASH and shutil.which("tar") and shutil.which("curl")), reason="needs bash, tar and curl"
)

BASE_FILES = {
    "api/requirements.txt": "fastapi==1\n",
    "api/main.py": "app = 1\n",
    "ipl_core/__init__.py": "",
    "Models/m.pkl": "model-1",
}


def _can_symlink(tmp: Path) -> bool:
    d = tmp / "probe"
    d.mkdir()
    subprocess.run([BASH, "-c", "mkdir t && ln -s t l"], cwd=d, capture_output=True)
    return (d / "l").is_symlink()


@pytest.fixture(scope="module")
def symlinks(tmp_path_factory):
    return _can_symlink(tmp_path_factory.mktemp("symprobe"))


needs_symlinks = pytest.mark.usefixtures("require_symlinks")


@pytest.fixture
def require_symlinks(symlinks):
    if not symlinks:
        pytest.skip("bash ln -s does not make real symlinks here (Windows without developer mode)")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


class Fake:
    """Fake GitHub + VM: serves releases over HTTP, fake sudo/uv on PATH log their calls."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.srv = tmp / "srv"
        (self.srv / "commits").mkdir(parents=True)
        (self.srv / "tar.gz").mkdir()
        self.base = tmp / "ipl"
        self.calls = tmp / "calls.log"
        self.n = 0
        self.files = dict(BASE_FILES)
        bindir = tmp / "bin"
        bindir.mkdir()
        for name, body in {
            "sudo": 'echo "sudo $*" >> "$IPL_CALLS"\n[ -z "${IPL_FAKE_SUDO_FAIL:-}" ] || exit 1\n',
            "uv": 'echo "uv $*" >> "$IPL_CALLS"\n[ -z "${IPL_FAKE_UV_FAIL:-}" ] || exit 1\n',
        }.items():
            (bindir / name).write_text("#!/bin/sh\n" + body, newline="\n")
            (bindir / name).chmod(0o755)
        handler = functools.partial(Quiet, directory=str(self.srv))
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.env = {
            **os.environ,
            "PATH": str(bindir) + os.pathsep + os.environ["PATH"],
            "IPL_BASE": self.base.as_posix(),
            "IPL_API_URL": f"{self.url}/commits/main",
            "IPL_TARBALL_URL": f"{self.url}/tar.gz",
            "IPL_PYTHON": sys.executable,
            "IPL_UV": (bindir / "uv").as_posix(),
            "IPL_CALLS": self.calls.as_posix(),
            "IPL_ALLOW_NO_FLOCK": "1",
            "NO_PROXY": "127.0.0.1",
            "no_proxy": "127.0.0.1",
        }

    def publish(self, corrupt=False, **changes):
        """Make a new main commit. changes maps path -> text (None deletes). Returns its sha."""
        self.n += 1
        for k, v in changes.items():
            if v is None:
                self.files.pop(k, None)
            else:
                self.files[k] = v
        sha = hashlib.sha1(f"c{self.n}".encode()).hexdigest()
        out = self.srv / "tar.gz" / sha
        if corrupt:
            out.write_bytes(b"\x1f\x8b\x08 this is not a complete gzip")
        else:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                for path, text in self.files.items():
                    data = text.encode()
                    ti = tarfile.TarInfo(f"IPL-2026-Predictor-{sha}/{path}")
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
            out.write_bytes(buf.getvalue())
        (self.srv / "commits" / "main").write_text(f'{{"sha": "{sha}"}}')
        return sha

    def run(self, **extra_env):
        return subprocess.run(
            [BASH, SCRIPT.as_posix()], env={**self.env, **extra_env}, capture_output=True, text=True
        )

    def calls_made(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def live(self):
        return os.path.realpath(self.base / "repo")

    def sha_file(self):
        return (self.base / "current.sha").read_text().strip()

    def releases(self):
        return sorted(p.name for p in (self.base / "releases").iterdir() if not p.name.startswith("."))


@pytest.fixture
def fake(tmp_path):
    f = Fake(tmp_path)
    yield f
    f.httpd.shutdown()


def first_run(fake):
    sha = fake.publish()
    r = fake.run()
    assert r.returncode == 0, r.stderr
    return sha


# ---- tests that need no real symlinks (run on Windows too) -------------------------------

def test_no_change_does_nothing(fake):
    sha = fake.publish()
    fake.base.mkdir()
    (fake.base / "current.sha").write_text(sha + "\n")
    r = fake.run()
    assert r.returncode == 0, r.stderr
    assert "up to date" in r.stdout
    assert fake.calls_made() == []
    assert not (fake.base / "releases").exists() or fake.releases() == []


def test_corrupt_tarball_fails_and_leaves_state(fake):
    old = fake.publish()
    fake.base.mkdir()
    (fake.base / "current.sha").write_text(old + "\n")
    fake.publish(corrupt=True)
    r = fake.run()
    assert r.returncode != 0
    assert "ERROR" in r.stderr
    assert fake.sha_file() == old
    assert not (fake.base / "repo").exists()
    assert fake.calls_made() == []
    assert fake.releases() == []  # nothing half-extracted was left behind


def test_bad_api_response_fails(fake):
    (fake.srv / "commits" / "main").write_text('{"sha": "not-a-sha"}')
    r = fake.run()
    assert r.returncode != 0
    assert "bad sha" in r.stderr


# ---- tests that need the symlink switch ---------------------------------------------------

@needs_symlinks
def test_first_run_lays_down_release_only(fake):
    sha = first_run(fake)
    assert fake.live().endswith(f"releases/{sha}") or fake.live().endswith(f"releases\\{sha}")
    assert fake.sha_file() == sha
    assert (fake.base / "repo" / "api" / "main.py").exists()
    assert fake.calls_made() == []  # no uv, no systemctl


@needs_symlinks
def test_second_run_same_commit_is_noop(fake):
    first_run(fake)
    before = fake.live()
    r = fake.run()
    assert r.returncode == 0 and "up to date" in r.stdout
    assert fake.live() == before
    assert fake.calls_made() == []


@needs_symlinks
def test_data_only_change_switches_without_restart(fake):
    first_run(fake)
    sha2 = fake.publish(**{"Models/m.pkl": "model-2"})
    r = fake.run()
    assert r.returncode == 0, r.stderr
    assert Path(fake.live()).name == sha2
    assert fake.sha_file() == sha2
    assert (fake.base / "repo" / "Models" / "m.pkl").read_text() == "model-2"
    assert fake.calls_made() == []


@needs_symlinks
@pytest.mark.parametrize("path", ["api/main.py", "ipl_core/__init__.py"])
def test_code_change_restarts_service(fake, path):
    first_run(fake)
    sha2 = fake.publish(**{path: "# changed\n"})
    r = fake.run()
    assert r.returncode == 0, r.stderr
    assert Path(fake.live()).name == sha2
    assert fake.calls_made() == ["sudo systemctl restart ipl-api"]


@needs_symlinks
def test_requirements_change_installs_then_restarts(fake):
    first_run(fake)
    sha2 = fake.publish(**{"api/requirements.txt": "fastapi==2\n"})
    r = fake.run()
    assert r.returncode == 0, r.stderr
    calls = fake.calls_made()
    assert len(calls) == 2
    assert calls[0].startswith("uv pip install --python ")
    assert f"releases/{sha2}/api/requirements.txt" in calls[0].replace("\\", "/")
    assert calls[1] == "sudo systemctl restart ipl-api"


@needs_symlinks
def test_failed_install_leaves_live_symlink(fake):
    sha1 = first_run(fake)
    fake.publish(**{"api/requirements.txt": "fastapi==2\n"})
    r = fake.run(IPL_FAKE_UV_FAIL="1")
    assert r.returncode != 0
    assert Path(fake.live()).name == sha1
    assert fake.sha_file() == sha1
    assert not any("systemctl" in c for c in fake.calls_made())


@needs_symlinks
def test_corrupt_tarball_after_first_release_keeps_symlink(fake):
    sha1 = first_run(fake)
    fake.publish(corrupt=True)
    r = fake.run()
    assert r.returncode != 0
    assert Path(fake.live()).name == sha1
    assert fake.sha_file() == sha1
    assert fake.releases() == [sha1]


@needs_symlinks
def test_keeps_only_two_releases(fake):
    shas = [first_run(fake)]
    for i in range(3):
        shas.append(fake.publish(**{"Models/m.pkl": f"model-{i + 2}"}))
        assert fake.run().returncode == 0
    assert fake.releases() == sorted(shas[-2:])
    assert Path(fake.live()).name == shas[-1]


@needs_symlinks
@pytest.mark.skipif(not shutil.which("flock"), reason="flock not installed")
def test_second_pull_skips_while_locked(fake):
    first_run(fake)
    fake.publish(**{"api/main.py": "# new\n"})
    lock = fake.base / "pull.lock"
    holder = subprocess.Popen(["flock", lock.as_posix(), "sleep", "5"])
    try:
        import time

        time.sleep(0.5)
        r = fake.run(IPL_ALLOW_NO_FLOCK="0")
        assert r.returncode == 0 and "another pull is running" in r.stdout
        assert fake.calls_made() == []
    finally:
        holder.kill()
        holder.wait()


@needs_symlinks
def test_failed_restart_is_retried_next_run(fake):
    first_run(fake)
    sha2 = fake.publish(**{"api/main.py": "# new\n"})
    sha1 = fake.sha_file()
    r = fake.run(IPL_FAKE_SUDO_FAIL="1")
    assert r.returncode != 0
    assert fake.sha_file() == sha1  # not advanced, so the restart is not forgotten
    r = fake.run()
    assert r.returncode == 0, r.stderr
    assert "up to date" not in r.stdout
    assert fake.calls_made() == ["sudo systemctl restart ipl-api"] * 2
    assert fake.sha_file() == sha2
    assert fake.run().stdout.count("up to date") == 1  # now it is done


@needs_symlinks
def test_failed_install_does_not_cost_the_rollback_release(fake):
    sha1 = first_run(fake)
    sha2 = fake.publish(**{"api/requirements.txt": "fastapi==2\n"})
    assert fake.run(IPL_FAKE_UV_FAIL="1").returncode != 0
    sha3 = fake.publish(**{"api/requirements.txt": "fastapi==3\n"})
    r = fake.run()
    assert r.returncode == 0, r.stderr
    assert Path(fake.live()).name == sha3
    assert fake.releases() == sorted([sha1, sha3])
    assert sha2 not in fake.releases()
