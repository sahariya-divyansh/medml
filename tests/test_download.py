"""The downloader against a local HTTP server that supports byte ranges."""

from __future__ import annotations

import hashlib
import http.server
import json
import re
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import pytest

from medml.core.download import (
    RemoteFile,
    download_files,
    is_intact,
    parse_sha256sums,
)


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    files: ClassVar[dict[str, bytes]] = {}
    requests: ClassVar[list[str]] = []

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, body: bool) -> None:
        data = self.files.get(self.path)
        self.requests.append(f"{self.command} {self.path} {self.headers.get('Range', '')}")
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        m = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            chunk = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(chunk)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        if body:
            self.wfile.write(chunk)

    def do_GET(self) -> None:
        self._send(body=True)

    def do_HEAD(self) -> None:
        self._send(body=False)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    _RangeHandler.files = {}
    _RangeHandler.requests = []
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_parse_sha256sums() -> None:
    text = "aa  a/b.dat\n# comment\n\nbb *c.hea\n"
    assert parse_sha256sums(text) == {"a/b.dat": "aa", "c.hea": "bb"}


def test_is_intact_checks_size_and_hash(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"hello")
    assert is_intact(RemoteFile("u", path, sha256=sha(b"hello")))
    assert not is_intact(RemoteFile("u", path, sha256=sha(b"other")))
    assert not is_intact(RemoteFile("u", path, size=4))
    assert not is_intact(RemoteFile("u", tmp_path / "missing"))


def test_downloads_verifies_and_skips(server: str, tmp_path: Path) -> None:
    payload = {f"/f{i}.bin": bytes([i]) * (1000 + i) for i in range(5)}
    _RangeHandler.files = payload
    files = [
        RemoteFile(server + k, tmp_path / k.strip("/"), sha256=sha(v)) for k, v in payload.items()
    ]
    summary = download_files(files, workers=3, show_progress=False)
    assert summary.ok and len(summary.downloaded) == 5
    assert all((tmp_path / k.strip("/")).read_bytes() == v for k, v in payload.items())
    assert not list(tmp_path.glob("*.part"))

    again = download_files(files, workers=3, show_progress=False)
    assert len(again.skipped) == 5 and not again.downloaded


def test_checksum_mismatch_is_reported_not_kept(server: str, tmp_path: Path) -> None:
    _RangeHandler.files = {"/x": b"corrupted"}
    f = RemoteFile(server + "/x", tmp_path / "x", sha256=sha(b"expected"))
    summary = download_files([f], show_progress=False)
    assert not summary.ok and "checksum" in summary.failed[f.dest]
    assert not f.dest.exists() and not (tmp_path / "x.part").exists()


def test_missing_file_is_reported(server: str, tmp_path: Path) -> None:
    summary = download_files([RemoteFile(server + "/nope", tmp_path / "n")], show_progress=False)
    assert not summary.ok


def test_ranged_download_resumes_from_journal(server: str, tmp_path: Path) -> None:
    data = bytes(range(256)) * 400  # 102,400 bytes -> 4 chunks of 32 KiB
    _RangeHandler.files = {"/big": data}
    dest = tmp_path / "big"
    part = tmp_path / "big.part"
    # Simulate an interrupted run: chunk 0 already written and journaled.
    part.write_bytes(data[:32768] + b"\0" * (len(data) - 32768))
    (tmp_path / "big.part.chunks").write_text(json.dumps([0]))
    f = RemoteFile(server + "/big", dest, sha256=sha(data), size=len(data))
    summary = download_files([f], ranged_threshold=10_000, ranged_chunk=32768, show_progress=False)
    assert summary.ok and dest.read_bytes() == data
    ranged = [r for r in _RangeHandler.requests if "bytes=" in r]
    assert len(ranged) == 3  # chunk 0 was not fetched again
    assert "bytes=0-" not in " ".join(ranged)
