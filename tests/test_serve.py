"""HTTP-server tests (DESIGN.md §10.3, M3)."""

from __future__ import annotations

import http.client
import os

import pytest

from claudebolt import serve


@pytest.fixture
def server(tmp_path):
    """A threaded no-cache server rooted at a mini artifacts tree on port 0."""
    root = tmp_path / "artifacts"
    run = root / "kernel_20260101_000000"
    run.mkdir(parents=True)
    (run / "viewer.html").write_text("<!DOCTYPE html><html><body>hello</body></html>")
    (run / "stage_final.s").write_text("s_endpgm\n")
    os.symlink(run.name, root / "latest")

    srv, _ = serve.serve_background(root, port=0, quiet=True)
    yield srv, srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _get(port: int, path: str):
    conn = http.client.HTTPConnection("localhost", port, timeout=5)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


def test_no_store_header(server):
    _, port = server
    for path in ("/", "/latest/viewer.html", "/latest/stage_final.s"):
        status, headers, _ = _get(port, path)
        assert status == 200, path
        assert "no-store" in headers["Cache-Control"], path
        assert headers["Pragma"] == "no-cache"
        assert headers["Expires"] == "0"


def test_serves_symlinked_latest(server):
    _, port = server
    status, _, body = _get(port, "/latest/viewer.html")
    assert status == 200
    assert b"hello" in body


def test_directory_listing_shows_runs(server):
    _, port = server
    status, _, body = _get(port, "/")
    assert status == 200
    assert b"latest" in body


def test_missing_file_404(server):
    _, port = server
    status, headers, _ = _get(port, "/latest/nope.html")
    assert status == 404
    assert "no-store" in headers["Cache-Control"]


def test_heal_latest_repoints_a_dangling_symlink(tmp_path):
    """A deleted run must not leave `latest` broken until the next collect."""
    root = tmp_path / "artifacts"
    run = root / "kernel_20260102_000000"
    run.mkdir(parents=True)
    os.symlink("gone", root / "latest")  # dangling

    healed = serve.heal_latest(root)
    assert healed == run
    assert (root / "latest").resolve() == run
    assert os.readlink(root / "latest") == run.name  # relative, so the server follows it


def test_heal_latest_creates_a_missing_symlink(tmp_path):
    root = tmp_path / "artifacts"
    run = root / "kernel_20260103_000000"
    run.mkdir(parents=True)
    assert serve.heal_latest(root) == run
    assert (root / "latest").resolve() == run


def test_heal_latest_picks_the_newest_run(tmp_path):
    root = tmp_path / "artifacts"
    old = root / "kernel_a"
    new = root / "kernel_b"
    old.mkdir(parents=True)
    new.mkdir()
    os.utime(old, (1, 1))
    os.utime(new, (2, 2))
    os.symlink("gone", root / "latest")
    assert serve.heal_latest(root) == new


def test_heal_latest_leaves_a_valid_link_alone(tmp_path):
    root = tmp_path / "artifacts"
    run = root / "kernel_x"
    run.mkdir(parents=True)
    os.symlink(run.name, root / "latest")
    assert serve.heal_latest(root) == run.resolve()


def test_heal_latest_no_runs_returns_none(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    assert serve.heal_latest(root) is None
    assert not (root / "latest").exists()


def test_heal_latest_leaves_a_real_directory_alone(tmp_path):
    root = tmp_path / "artifacts"
    (root / "latest").mkdir(parents=True)
    assert serve.heal_latest(root) is None
    assert (root / "latest").is_dir() and not (root / "latest").is_symlink()


def test_make_server_creates_the_root(tmp_path):
    root = tmp_path / "does_not_exist_yet"
    srv = serve.make_server(root, port=0, quiet=True)
    try:
        assert root.is_dir()
        assert srv.server_address[1] > 0
    finally:
        srv.server_close()
