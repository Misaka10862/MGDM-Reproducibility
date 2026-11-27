"""Fetch the Pocket2Mol CrossDocked archive and split on the experiment host."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import requests


MIRROR = "https://hf-mirror.com/datasets/Yukk1Zz/if3-crossdocked2020/resolve/main"
ARCHIVE = "crossdocked_pocket10.tar.gz"
ARCHIVE_SIZE = 1616333272
ARCHIVE_SHA256 = "698ac76731ff3377df8baedd13f46b8c0ca24ebe619855af94ee9f91fd0bc6c6"
SPLIT = "pocket2mol_split.pt"
SPLIT_SHA256 = "7ba210bc9b8a89034b8e189f26dd055141b0cbcc7aab66898d68e84140ad6e3b"
CHUNK_SIZE = 16 * 1024 * 1024


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")


def download_range(url, fd, start, end):
    offset = start
    for attempt in range(5):
        if offset == end:
            return start
        try:
            headers = {"Range": f"bytes={offset}-{end - 1}", "Accept-Encoding": "identity"}
            with requests.get(url, headers=headers, stream=True, timeout=(15, 40)) as response:
                expected = f"bytes {offset}-{end - 1}/{ARCHIVE_SIZE}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Range {offset}:{end} returned HTTP {response.status_code}")
                for block in response.iter_content(chunk_size=256 * 1024):
                    if offset + len(block) > end or os.pwrite(fd, block, offset) != len(block):
                        raise OSError(f"Could not write complete range {offset}:{end}")
                    offset += len(block)
        except requests.RequestException:
            time.sleep(2 ** attempt)
    if offset != end:
        raise RuntimeError(f"Download stalled at {offset} of range {start}:{end}")
    return start


def save_progress(path, progress):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(progress), encoding="utf-8")
    staging.replace(path)


def fetch_archive(destination, url, workers):
    if destination.exists():
        verify(destination, ARCHIVE_SHA256)
        return

    partial = destination.with_suffix(".gz.part")
    ledger = destination.with_suffix(".gz.ranges.json")
    if ledger.exists():
        progress = json.loads(ledger.read_text(encoding="utf-8"))
        if not partial.exists() or progress["sha256"] != ARCHIVE_SHA256:
            raise ValueError(f"Range ledger does not match {partial}")
    else:
        prefix = partial.stat().st_size if partial.exists() else 0
        if prefix > ARCHIVE_SIZE:
            raise ValueError(f"File is larger than the published archive: {partial}")
        progress = {"sha256": ARCHIVE_SHA256, "prefix": prefix, "done": []}
        save_progress(ledger, progress)

    done = set(progress["done"])
    ranges = {
        start: min(start + CHUNK_SIZE, ARCHIVE_SIZE)
        for start in range(progress["prefix"], ARCHIVE_SIZE, CHUNK_SIZE)
    }
    fd = os.open(partial, os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(download_range, url, fd, start, end)
                     for start, end in ranges.items() if start not in done]
            for task in as_completed(tasks):
                done.add(task.result())
                os.fsync(fd)
                progress["done"] = sorted(done)
                save_progress(ledger, progress)
                downloaded = progress["prefix"] + sum(ranges[start] - start for start in done)
                print(f"CrossDocked download: {downloaded:,}/{ARCHIVE_SIZE:,} bytes", flush=True)
    finally:
        os.close(fd)

    verify(partial, ARCHIVE_SHA256)
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--archive-url", default=f"{MIRROR}/{ARCHIVE}")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".crossdocked.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        archive = args.output / ARCHIVE
        fetch_archive(archive, args.archive_url, args.workers)
        split = args.output / SPLIT
        if not split.exists():
            staging = split.with_suffix(".pt.part")
            with requests.get(f"{MIRROR}/split_by_name.pt", stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                with staging.open("wb") as stream:
                    for block in response.iter_content(chunk_size=256 * 1024):
                        stream.write(block)
            verify(staging, SPLIT_SHA256)
            staging.replace(split)
        verify(split, SPLIT_SHA256)

        marker = args.output / ".crossdocked-extracted"
        index = args.output / "crossdocked_pocket10" / "index.pkl"
        if not (marker.exists() and index.exists()):
            subprocess.run(
                ["tar", "--no-same-owner", "--no-same-permissions", "-xzf", str(archive), "-C", str(args.output)],
                check=True,
            )
            if not index.is_file():
                raise FileNotFoundError(index)
            marker.write_text(ARCHIVE_SHA256 + "\n", encoding="utf-8")
        print(f"Verified CrossDocked archive and split: {args.output}", flush=True)


if __name__ == "__main__":
    main()
