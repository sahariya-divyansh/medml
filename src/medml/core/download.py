"""Parallel, resumable, checksum-verified file downloads.

Every dataset in this project is fetched through this module, so the guarantees are the
same everywhere:

* **Idempotent.** A file that already exists with the expected SHA-256 (or size, when no
  hash is published) is skipped, so ``download`` can be re-run safely after an interruption.
* **Atomic.** Bytes go to ``<name>.part`` and the file is renamed only after verification,
  so a crash never leaves a truncated file that looks complete.
* **Resumable for large files.** Files above ``ranged_threshold`` are fetched as parallel
  HTTP range requests into a pre-allocated file; finished chunks are recorded in a sidecar
  journal and are not fetched again after a restart.
* **Verified.** Hashes come from the publisher (PhysioNet's ``SHA256SUMS.txt``) or are
  pinned in code, never computed from the download itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from medml.core.logging import get_logger

log = get_logger(__name__)

_CHUNK = 1 << 20  # 1 MiB streaming buffer


class ChecksumError(RuntimeError):
    """The downloaded bytes do not match the published checksum."""


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """A file to fetch: where from, where to, and how to tell that it is intact."""

    url: str
    dest: Path
    sha256: str | None = None
    md5: str | None = None
    size: int | None = None


@dataclass(slots=True)
class DownloadSummary:
    downloaded: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    failed: dict[Path, str] = field(default_factory=dict)
    bytes_fetched: int = 0

    @property
    def ok(self) -> bool:
        return not self.failed


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as fh:
        while block := fh.read(8 * _CHUNK):
            h.update(block)
    return h.hexdigest()


def is_intact(file: RemoteFile, path: Path | None = None) -> bool:
    """True if ``path`` (default: the destination) matches every check the file declares."""
    target = path or file.dest
    if not target.is_file():
        return False
    if file.size is not None and target.stat().st_size != file.size:
        return False
    if file.sha256 is not None:
        return file_digest(target, "sha256") == file.sha256.lower()
    if file.md5 is not None:
        return file_digest(target, "md5") == file.md5.lower()
    return True


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``<hex>  <relative/path>`` lines (the format of PhysioNet's SHA256SUMS.txt)."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition(" ")
        out[name.strip().lstrip("*")] = digest.lower()
    return out


def make_client(timeout: float = 60.0) -> httpx.Client:
    # trust_env picks up HTTPS_PROXY and SSL_CERT_FILE, which matters behind corporate proxies.
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=30.0),
        follow_redirects=True,
        trust_env=True,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        headers={"User-Agent": "medml-downloader/0.1"},
    )


def fetch_text(url: str, client: httpx.Client | None = None) -> str:
    own = client is None
    c = client or make_client()
    try:
        resp = _with_retries(lambda: _get_checked(c, url), what=url)
        return resp.text
    finally:
        if own:
            c.close()


def _get_checked(
    client: httpx.Client, url: str, headers: dict[str, str] | None = None
) -> httpx.Response:
    resp = client.get(url, headers=headers)
    resp.raise_for_status()
    return resp


def _with_retries[T](fn: Callable[[], T], *, what: str, retries: int = 5) -> T:
    delay = 1.0
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            # 4xx other than 408/429 will not get better by retrying.
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                raise
            if attempt == retries:
                raise
            log.debug("retry %d/%d for %s after %s", attempt, retries, what, exc)
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise AssertionError("unreachable")


def _head_size(client: httpx.Client, url: str) -> tuple[int | None, bool]:
    resp = _with_retries(lambda: client.head(url), what=url)
    if resp.status_code >= 400:
        return None, False
    length = resp.headers.get("content-length")
    accepts = resp.headers.get("accept-ranges", "").lower() == "bytes"
    return (int(length) if length else None), accepts


def _stream_to(client: httpx.Client, url: str, part: Path, advance: Callable[[int], None]) -> int:
    fetched = 0
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with part.open("wb") as fh:
            for block in resp.iter_bytes(_CHUNK):
                fh.write(block)
                fetched += len(block)
                advance(len(block))
    return fetched


def _ranged_download(
    client: httpx.Client,
    url: str,
    part: Path,
    size: int,
    advance: Callable[[int], None],
    *,
    chunk_bytes: int,
    workers: int,
) -> int:
    """Fetch ``url`` as parallel byte ranges into ``part``; resumable via a JSON journal."""
    journal = part.with_name(part.name + ".chunks")
    done: set[int] = set()
    if part.exists() and journal.exists() and part.stat().st_size == size:
        done = set(json.loads(journal.read_text()))
    else:
        with part.open("wb") as fh:
            fh.truncate(size)
        journal.write_text("[]")

    n_chunks = (size + chunk_bytes - 1) // chunk_bytes
    todo = [i for i in range(n_chunks) if i not in done]
    already = sum(min(chunk_bytes, size - i * chunk_bytes) for i in done)
    advance(already)
    lock = threading.Lock()
    fd = os.open(part, os.O_WRONLY)

    def fetch_chunk(idx: int) -> int:
        start = idx * chunk_bytes
        end = min(start + chunk_bytes, size) - 1

        def attempt() -> int:
            offset = start
            with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as resp:
                resp.raise_for_status()
                if resp.status_code != 206:
                    raise httpx.TransportError("server ignored the Range header")
                for block in resp.iter_bytes(_CHUNK):
                    os.pwrite(fd, block, offset)
                    offset += len(block)
            if offset != end + 1:
                raise httpx.TransportError(f"short range read: {offset - start} bytes")
            return end + 1 - start

        n = _with_retries(attempt, what=f"{url} [{start}-{end}]", retries=8)
        advance(n)
        with lock:
            done.add(idx)
            journal.write_text(json.dumps(sorted(done)))
        return n

    fetched = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in as_completed([pool.submit(fetch_chunk, i) for i in todo]):
                fetched += fut.result()
    finally:
        os.close(fd)
    journal.unlink(missing_ok=True)
    return fetched


def _verify_and_commit(file: RemoteFile, part: Path) -> None:
    if not is_intact(file, part):
        actual = file_digest(part, "sha256" if file.sha256 else "md5")
        part.unlink(missing_ok=True)
        raise ChecksumError(f"{file.dest.name}: checksum mismatch (got {actual})")
    part.replace(file.dest)


def download_files(
    files: Sequence[RemoteFile],
    *,
    workers: int = 16,
    ranged_threshold: int = 256 << 20,
    ranged_chunk: int = 32 << 20,
    description: str = "downloading",
    show_progress: bool = True,
) -> DownloadSummary:
    """Download ``files`` concurrently. Returns a summary; never raises for single-file errors."""
    summary = DownloadSummary()
    pending: list[RemoteFile] = []
    for f in files:
        if is_intact(f):
            summary.skipped.append(f.dest)
        else:
            pending.append(f)
    if not pending:
        log.info("%s: all %d files already present and verified", description, len(files))
        return summary

    total = sum(f.size or 0 for f in pending) or None
    progress = Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        disable=not show_progress,
    )
    lock = threading.Lock()

    with make_client() as client, progress:
        task = progress.add_task(f"{description} ({len(pending)} files)", total=total)

        def advance(n: int) -> None:
            with lock:
                summary.bytes_fetched += n
            progress.advance(task, n)

        def one(f: RemoteFile) -> Path:
            f.dest.parent.mkdir(parents=True, exist_ok=True)
            part = f.dest.with_name(f.dest.name + ".part")
            size = f.size
            accepts_ranges = False
            if size is None or size >= ranged_threshold:
                head_size, accepts_ranges = _head_size(client, f.url)
                size = size or head_size
            if size is not None and size >= ranged_threshold and accepts_ranges:
                _ranged_download(
                    client, f.url, part, size, advance, chunk_bytes=ranged_chunk, workers=workers
                )
            else:
                _with_retries(lambda: _stream_to(client, f.url, part, advance), what=f.url)
            _verify_and_commit(f, part)
            return f.dest

        # Large files parallelise internally; run them one at a time so they get the bandwidth.
        large = [f for f in pending if (f.size or 0) >= ranged_threshold]
        small = [f for f in pending if (f.size or 0) < ranged_threshold]
        for f in large:
            try:
                summary.downloaded.append(one(f))
            except Exception as exc:
                summary.failed[f.dest] = repr(exc)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(one, f): f for f in small}
            for fut in as_completed(futures):
                f = futures[fut]
                try:
                    summary.downloaded.append(fut.result())
                except Exception as exc:
                    summary.failed[f.dest] = repr(exc)

    log.info(
        "%s: %d downloaded, %d already present, %d failed (%.1f MB fetched)",
        description,
        len(summary.downloaded),
        len(summary.skipped),
        len(summary.failed),
        summary.bytes_fetched / 1e6,
    )
    for path, err in list(summary.failed.items())[:10]:
        log.error("failed: %s: %s", path, err)
    return summary


def physionet_files(
    base_url: str,
    dest_root: Path,
    include: Callable[[str], bool],
    *,
    client: httpx.Client | None = None,
) -> list[RemoteFile]:
    """List files of a PhysioNet project from its published SHA256SUMS.txt.

    ``base_url`` is the versioned project root, e.g.
    ``https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3``. The manifest is the source of
    truth for both the file list and the checksums.
    """
    sums = parse_sha256sums(fetch_text(f"{base_url}/SHA256SUMS.txt", client))
    selected: Iterable[tuple[str, str]] = ((n, h) for n, h in sums.items() if include(n))
    return [
        RemoteFile(url=f"{base_url}/{name}", dest=dest_root / name, sha256=digest)
        for name, digest in sorted(selected)
    ]
