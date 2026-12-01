"""Download with a sha256 digest, and safe archive extraction (datasets and toolchains)."""

from __future__ import annotations

import hashlib
import http.client
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from arktor_bench.utils.progress import transferred

_DOWNLOAD_TIMEOUT_S = 60           # per connect / read, not the whole download


class FetchError(Exception):
    """A download, a read or an extraction failed. The caller decides what that stops."""


def download(url: str, dest: Path) -> str:
    """Download url to dest and return its sha256. The bytes done so far are reported to the
    shared work it is part of."""
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as resp, dest.open("wb") as f:
            total = int(resp.headers.get("Content-Length", 0)) or None   # None: size unknown
            done = 0
            while chunk := resp.read(1 << 16):
                digest.update(chunk)
                f.write(chunk)
                done += len(chunk)
                transferred(done, total)
    except (OSError, http.client.HTTPException) as e:   # e.g. URLError, timeout, IncompleteRead
        raise FetchError(f"download {url} failed: {e}") from e
    return digest.hexdigest()


def read_url(url: str) -> bytes:
    """The body at url, for a small document such as a release manifest."""
    try:
        with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as resp:
            body: bytes = resp.read()
    except (OSError, http.client.HTTPException) as e:
        raise FetchError(f"read {url} failed: {e}") from e
    return body


def extract(archive: Path, dest: Path) -> None:
    """Unpack a zip or tar archive into dest, keeping every member inside it."""
    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    path = Path(zf.extract(info, dest))   # drops absolute and '..' member paths
                    if exec_bits := info.external_attr >> 16 & 0o111:   # zipfile ignores modes
                        path.chmod(path.stat().st_mode | exec_bits)
        else:
            with tarfile.open(archive) as tf:
                tf.extractall(dest, filter="data")   # refuses members escaping dest; keeps modes
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as e:
        raise FetchError(f"cannot extract {archive.name}: {e}") from e
