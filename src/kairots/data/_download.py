"""Download raw dataset files declared by sources.

A source lists its files as `RemoteFile`s; `fetch` is the only download code.
Each file is streamed to `.<name>.part`.
It resumes with an HTTP Range request after an interruption.
Every mirror is tried with retries.
The file is checked against the declared checksum before it is renamed into place.
A file that is already in place is not fetched.
Archives are unpacked into a directory next to them, with members that would escape it rejected."""

import hashlib
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

ATTEMPTS = 3
TIMEOUT_SECONDS = 60
BLOCK_BYTES = 1 << 20
USER_AGENT = "kairots-downloader"


@dataclass(frozen=True, kw_only=True)
class RemoteFile:
    """One raw file: where it goes under the source's raw directory, and its origin.

    Args:
        path: Location relative to the source's `raw_path`.
        urls: Mirrors, tried in order.
        sha256: Expected SHA-256 digest.
        md5: Expected MD5 digest when the archive publishes only MD5.
        extract: For an archive, the directory (relative to `raw_path`) to unpack
        into."""

    path: str
    urls: tuple[str, ...]
    sha256: str | None = None
    md5: str | None = None
    extract: str | None = None


class ChecksumError(ValueError):
    """Downloaded content does not match the expected digest."""


def fetch(*, remote: RemoteFile, root: Path) -> Path:
    """Make `root / remote.path` present and verified; return the usable path."""
    target = root / remote.path
    if remote.extract is not None and (root / remote.extract).is_dir():
        return root / remote.extract
    if not target.is_file():
        _download(remote=remote, target=target)
    if remote.extract is None:
        return target
    unpacked = extract_archive(archive=target, directory=root / remote.extract)
    target.unlink()
    return unpacked


def _download(*, remote: RemoteFile, target: Path) -> None:
    """Try each URL in turn until one gives a verified file."""
    errors: list[str] = []
    failure_type: type[Exception] = ConnectionError
    for url in remote.urls:
        failure = _attempt_url(url=url, remote=remote, target=target, errors=errors)
        if failure is None:
            return
        failure_type = failure
    raise failure_type(f"could not download {remote.path}:\n  " + "\n  ".join(errors))


def _attempt_url(
    *, url: str, remote: RemoteFile, target: Path, errors: list[str]
) -> type[Exception] | None:
    """Download from one URL with retries; None on success, else the kind of failure."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            _stream(url=url, target=target, sha256=remote.sha256, md5=remote.md5)
            return None
        except ChecksumError as error:
            errors.append(f"{url}: {error}")
            return ChecksumError
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            errors.append(f"{url} (attempt {attempt}): {error}")
            permanent = url.startswith("file:") or (
                isinstance(error, urllib.error.HTTPError) and error.code < 500
            )
            if permanent:
                return ConnectionError  # a 4xx or a missing local file will not change
            time.sleep(2**attempt if attempt < ATTEMPTS else 0)
    return ConnectionError


def _stream(*, url: str, target: Path, sha256: str | None, md5: str | None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    # A fixed .part name lets a rerun resume, but two processes downloading
    # the same file at once would clash; add a lock file if that ever happens.
    partial = target.with_name(f".{target.name}.part")
    offset = partial.stat().st_size if partial.is_file() else 0
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        response_context = urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)
    except urllib.error.HTTPError as error:
        # A .part larger than the file (an earlier bad resume) draws a 416.
        # Drop it and fetch the whole file once.
        if error.code == 416 and offset:
            partial.unlink()
            _stream(url=url, target=target, sha256=sha256, md5=md5)
            return
        raise
    with response_context as response:
        # Servers (and file://) that ignore Range send the whole file: start
        # over. Some answer 206 yet still send from byte 0, so a resume is
        # trusted only when Content-Range starts exactly at the offset.
        content_range = response.headers.get("Content-Range", "")
        resumed = (
            offset > 0
            and getattr(response, "status", None) == 206
            and content_range.startswith(f"bytes {offset}-")
        )
        total = response.headers.get("Content-Length")
        expected = int(total) + (offset if resumed else 0) if total else None
        with partial.open("ab" if resumed else "wb") as output:
            written = offset if resumed else 0
            reported = 0
            for block in iter(lambda: response.read(BLOCK_BYTES), b""):
                output.write(block)
                written += len(block)
                if expected and written * 10 // expected > reported:
                    reported = written * 10 // expected
                    print(
                        f"  {target.name}: {written / 1e6:.1f}/{expected / 1e6:.1f} MB",
                        file=sys.stderr,
                    )
    if expected is not None and partial.stat().st_size != expected:
        raise OSError(f"{url} ended early at {partial.stat().st_size} of {expected}")
    checksum = sha256 or md5
    if checksum is not None:
        algorithm = "sha256" if sha256 else "md5"
        with partial.open("rb") as handle:
            digest = hashlib.file_digest(
                handle, lambda: hashlib.new(algorithm, usedforsecurity=False)
            ).hexdigest()
        if digest != checksum:
            partial.unlink()
            raise ChecksumError(f"{url} {algorithm} {digest} does not match {checksum}")
    os.replace(partial, target)


def extract_archive(*, archive: Path, directory: Path) -> Path:
    """Unpack a zip or tar archive into `directory`, refusing unsafe members.

    A member whose path would land outside the directory is refused.
    Tar links and special files are refused as well.
    The archive itself is kept.
    """
    build = directory.with_name(f".{directory.name}-{uuid.uuid4().hex[:8]}")
    try:
        build.mkdir(parents=True)
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.namelist():
                    if not (build / member).resolve().is_relative_to(build.resolve()):
                        raise ValueError(
                            f"{archive.name} member escapes target: {member}"
                        )
                bundle.extractall(build)
        elif tarfile.is_tarfile(archive):
            with tarfile.open(archive) as bundle:
                for member in bundle.getmembers():
                    if not (member.isfile() or member.isdir()):
                        raise ValueError(
                            f"{archive.name} member is not a plain file: {member.name}"
                        )
                    target = (build / member.name).resolve()
                    if not target.is_relative_to(build.resolve()):
                        raise ValueError(
                            f"{archive.name} member escapes target: {member.name}"
                        )
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = bundle.extractfile(member)
                    if source is None:
                        raise ValueError(
                            f"{archive.name} member is unreadable: {member.name}"
                        )
                    with source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
        else:
            raise ValueError(f"{archive.name} is not a zip or tar archive")
        os.replace(build, directory)
    finally:
        shutil.rmtree(build, ignore_errors=True)
    return directory
