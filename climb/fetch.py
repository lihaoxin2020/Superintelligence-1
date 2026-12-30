"""Fetch pinned public artifacts. Only the bounded prefixes of large JSON lines shards are needed."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(os.getenv("SI_ROOT", Path.home() / "si1-climb"))
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())


def raw_path(key):
    return ROOT / "raw" / key / SOURCES[key]["rev"]


def paths(key):
    return [raw_path(key) / f for f in SOURCES[key]["files"]]


def fetch(key, name):
    spec = SOURCES[key]
    prefix = "" if spec.get("model") else "datasets/"
    url = f"https://huggingface.co/{prefix}{spec['repo']}/resolve/{spec['rev']}/{name}"
    target = raw_path(key) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    limit = spec.get("max_mib", 0) * (1 << 20)
    temp = target.with_name(target.name + ".partial")
    receipt = target.with_name(target.name + ".receipt")
    if receipt.exists() and target.exists():
        check = json.loads(receipt.read_text())
        if (
            check["limit"] == limit
            and check["size"] == target.stat().st_size
            and check["sha256"] == digest(target)
        ):
            return
    for attempt in range(5):
        try:
            start = time.monotonic()
            headers = {"Accept-Encoding": "identity"}
            if limit:
                headers["Range"] = f"bytes=0-{limit - 1}"
            with requests.get(url, stream=True, timeout=(20, 120), headers=headers) as response:
                if response.status_code not in (200, 206):
                    raise ValueError(f"HTTP {response.status_code}")
                expected = int(response.headers.get("Content-Length", 0))
                if response.status_code == 206:
                    assert response.headers["Content-Range"].startswith("bytes 0-")
                    assert limit
                with temp.open("wb") as stream:
                    for block in response.iter_content(1 << 20):
                        stream.write(block[: limit - stream.tell()] if limit else block)
                        if limit and stream.tell() == limit:
                            break
                size = temp.stat().st_size
                if not size or (expected and size != min(expected, limit or expected)):
                    raise IOError(f"size {size}, expected {expected}")
                sha = digest(temp)
                etag = (
                    response.history[0].headers.get("x-linked-etag", "").strip('"')
                    if response.history
                    else ""
                )
                if not limit and len(etag) == 64 and etag.lower() != sha:
                    raise IOError("LFS sha256 mismatch")
                temp.replace(target)
                receipt.write_text(json.dumps(dict(sha256=sha, size=size, limit=limit)))
                print(f"{key}/{name}: {size:,} bytes in {time.monotonic()-start:.1f}s", flush=True)
                return
        except (ValueError, OSError, requests.RequestException) as ex:
            reason = str(ex)[:95].split("?")[0]
            print(f"{key}/{name}: attempt {attempt + 1} failed ({reason})", flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(f"Cannot fetch {key}/{name}")


def digest(file, *, release=False):
    """Hash a file, optionally releasing completed ranges during large one-pass audits."""
    with file.open("rb") as stream:
        if not release or not hasattr(os, "posix_fadvise"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        sha = hashlib.sha256()
        start = 0
        while chunk := stream.read(1 << 20):
            sha.update(chunk)
            end = stream.tell()
            if end - start >= 32 << 20:
                try:
                    os.posix_fadvise(stream.fileno(), start, end - start, os.POSIX_FADV_DONTNEED)
                except OSError:
                    # Storage backends may not implement this optional hint.
                    pass
                start = end
        return sha.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with cf.ThreadPoolExecutor(args.workers) as pool:
        tasks = [
            pool.submit(fetch, key, name) for key in args.keys or SOURCES for name in SOURCES[key]["files"]
        ]
        for task in cf.as_completed(tasks):
            task.result()
