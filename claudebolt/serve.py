"""No-cache static HTTP server for the artifacts directory.

Rooted at ``artifacts/`` so the ``latest/`` symlink resolves and the URL stays
stable across runs.  No-cache headers matter because the whole point is to
re-run the tool and hit reload behind an SSH tunnel.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import os
import socketserver
import threading
from pathlib import Path


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    """`SimpleHTTPRequestHandler` that forbids caching and follows `latest/`."""

    quiet = False

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        if not self.quiet:
            print(f"{self.address_string()} - {fmt % args}", flush=True)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(directory: Path | str, port: int = 8089, quiet: bool = False) -> ThreadedHTTPServer:
    """Build (but do not start) a server rooted at `directory`.

    Pass ``port=0`` to let the OS pick a free port — useful in tests.
    """
    directory = str(Path(directory).resolve())
    os.makedirs(directory, exist_ok=True)

    class _Handler(NoCacheHandler):
        pass

    _Handler.quiet = quiet
    return ThreadedHTTPServer(
        ("", port),
        functools.partial(_Handler, directory=directory),  # type: ignore[arg-type]
    )


def serve_background(directory: Path | str, port: int = 8089, quiet: bool = True):
    """Start a server on a daemon thread; returns ``(server, thread)``."""
    server = make_server(directory, port, quiet=quiet)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def heal_latest(root: Path | str) -> Path | None:
    """Repoint a broken ``latest`` symlink at the newest real run.

    ``collect`` fixes ``latest`` on the next run, but between runs a deleted
    target leaves it dangling and ``/latest/viewer.html`` 404s with no hint.
    Serving is the moment that bites, so heal it here: if ``latest`` is missing
    or dangling, point it (relatively, so the server can follow it) at the most
    recently modified run directory.  Returns the run it now points at, if any.
    """
    root = Path(root)
    latest = root / "latest"
    # a valid symlink resolves to an existing directory: nothing to do
    if latest.is_symlink() and latest.exists():
        return latest.resolve()
    if latest.exists() and not latest.is_symlink():
        return None  # a real directory named "latest"; leave it alone

    runs = [
        p for p in root.iterdir()
        if p.is_dir() and p.name != "latest" and not p.is_symlink()
    ]
    if not runs:
        return None
    newest = max(runs, key=lambda p: p.stat().st_mtime)
    if latest.is_symlink():
        latest.unlink()
    latest.symlink_to(newest.name)
    return newest


def main(argv: list[str] | None = None) -> int:
    from .collect import resolve_artifacts_root

    ap = argparse.ArgumentParser(description="Serve claudebolt artifacts with no-cache headers")
    ap.add_argument("port", nargs="?", type=int, default=8089)
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    root = resolve_artifacts_root(args.artifacts)
    healed = heal_latest(root)
    if healed is not None:
        print(f"latest -> {healed.name}", flush=True)
    else:
        print("warning: no runs under artifacts root; latest/ will 404", flush=True)
    server = make_server(root, args.port, quiet=args.quiet)
    actual = server.server_address[1]
    print(f"serving {root} on port {actual} (no-cache)", flush=True)
    print(f"  http://localhost:{actual}/latest/viewer.html", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
