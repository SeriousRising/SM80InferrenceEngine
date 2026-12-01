"""Stage the pinned Hy4 checkpoint and its upstream tokenizer on the model volume."""
import argparse
import concurrent.futures
import datetime
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from urllib.parse import quote
from urllib.request import urlopen


CHECKPOINT = ("Avifenesh/Hy4-flash-NVFP4", "f9eac06cf022cfd3dc2e8ed423922466b2adcd87")
UPSTREAM = ("tencent/Hy4-flash", "d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959")
TOKENIZER_FILES = {"config.json", "tokenizer.json", "tokenizer_config.json",
                   "generation_config.json", "chat_template.jinja", "LICENSE"}


class DownloadPacer:
    """Share a host's rate-limit cooldown across the active downloads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ready_at = 0.0

    def wait(self):
        while True:
            with self.lock:
                delay = self.ready_at - time.monotonic()
            if delay <= 0:
                return
            time.sleep(delay)

    def defer(self, seconds):
        with self.lock:
            self.ready_at = max(self.ready_at, time.monotonic() + seconds)


def cooldown(headers, attempt):
    # curl emits one HTTP header block per redirect. Honor the responding server's
    # Retry-After value or the HF resolver's remaining-window time, in seconds.
    blocks = re.split(r"\r?\n\r?\n", headers.strip())
    lines = blocks[-1].splitlines()
    if not lines or not re.match(r"HTTP/\S+ 429\b", lines[0]):
        return None
    fields = dict(line.lower().split(":", 1) for line in lines[1:] if ":" in line)
    retry = fields.get("retry-after", "").strip()
    if retry.isdigit():
        return int(retry) + 1
    if retry:
        try:
            return max(1.0, parsedate_to_datetime(retry).timestamp() - time.time() + 1)
        except (ValueError, TypeError, OverflowError):
            pass
    window = re.search(r"\bt=(\d+)", fields.get("ratelimit", ""))
    return int(window[1]) + 1 if window else min(900, 60 * 2 ** attempt)


def manifest():
    files = []
    for (repo, rev), directory in [(CHECKPOINT, "Hy4-flash-NVFP4"), (UPSTREAM, "Hy4-flash-tokenizer")]:
        with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", timeout=60) as response:
            meta = json.load(response)
        if meta["sha"] != rev:
            raise ValueError(f"revision mismatch for {repo}")
        for file in meta["siblings"]:
            name = file["rfilename"]
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"invalid repository path {name}")
            if repo == UPSTREAM[0] and name not in TOKENIZER_FILES:
                continue
            lfs = file.get("lfs")
            files.append(dict(repo=repo, rev=rev, name=name, directory=directory,
                              size=file["size"], blob=file["blobId"],
                              lfs_sha256=lfs["sha256"] if lfs else None))
    shards = [f for f in files if f["name"].endswith(".safetensors")]
    if len(shards) != 50 or not all(f["lfs_sha256"] for f in shards):
        raise ValueError("expected 50 SHA-256-addressed checkpoint shards")
    if {f["name"] for f in files if f["repo"] == UPSTREAM[0]} != TOKENIZER_FILES:
        raise ValueError("incomplete upstream tokenizer")
    return files


def validate(path, file):
    if path.stat().st_size != file["size"]:
        raise ValueError(f"size mismatch for {path.name}")
    sha = hashlib.sha256()
    git = None if file["lfs_sha256"] else hashlib.sha1(f"blob {file['size']}\0".encode())
    with path.open("rb") as reader:
        while block := reader.read(4 << 20):
            sha.update(block)
            if git is not None:
                git.update(block)
        os.posix_fadvise(reader.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    digest = sha.hexdigest()
    actual = git.hexdigest() if git is not None else digest
    expected = file["blob"] if git is not None else file["lfs_sha256"]
    if actual != expected:
        raise ValueError(f"hash mismatch for {path.name}")
    return digest


def stage(root, file, pacer=None):
    if pacer is None:
        pacer = DownloadPacer()
    target = root / "models" / file["directory"] / file["name"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        digest = validate(target, file)
    else:
        part = target.with_name(target.name + ".partial")
        url = f"https://huggingface.co/{file['repo']}/resolve/{file['rev']}/{quote(file['name'])}"
        for attempt in range(8):
            if part.exists() and part.stat().st_size > file["size"]:
                part.rename(part.with_name(part.name + f".invalid-{time.time_ns()}"))
            if not part.exists() or part.stat().st_size != file["size"]:
                pacer.wait()
                proc = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                                       "--dump-header", "-",
                                       "--connect-timeout", "30", "--speed-limit", "1024",
                                       "--speed-time", "90", "--continue-at", "-", "--output", str(part),
                                       f"{url}?download=true"], stdout=subprocess.PIPE)
                if proc.returncode and attempt < 7:
                    delay = cooldown(proc.stdout.decode("latin1"), attempt)
                    if delay is None:
                        time.sleep(min(60, 2 ** attempt))
                    else:
                        print(f"rate limited on {file['name']}; resuming after {delay:.0f}s", flush=True)
                        pacer.defer(delay)
                    continue
                proc.check_returncode()
            try:
                digest = validate(part, file)
            except ValueError:
                if attempt == 7:
                    raise
                part.rename(part.with_name(part.name + f".invalid-{time.time_ns()}"))
                continue
            part.rename(target)
            break
    print(f"verified {file['directory']}/{file['name']} {file['size']} {digest}", flush=True)
    return {**file, "sha256": digest}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/mnt/cmpmodel/hy4-flash-data"))
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 17), metavar="1..16")
    args = ap.parse_args()
    files = manifest()
    print(json.dumps({"files": len(files), "bytes": sum(f["size"] for f in files),
                      "shard_bytes": sum(f["size"] for f in files if f["name"].endswith(".safetensors")),
                      "checkpoint": CHECKPOINT, "upstream": UPSTREAM}), flush=True)
    if not args.execute:
        return
    private = args.root / ".local" / "stage"
    private.mkdir(parents=True, exist_ok=True)
    with (private / "stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        needed = 0
        for file in files:
            target = args.root / "models" / file["directory"] / file["name"]
            part = target.with_name(target.name + ".partial")
            if not target.exists():
                staged = part.stat().st_size if part.exists() else 0
                needed += file["size"] - (staged if staged <= file["size"] else 0)
        if shutil.disk_usage(args.root).free < needed:
            raise OSError("insufficient space for the remaining checkpoint")
        # Fetch metadata and the first target layers early for single-layer oracle runs.
        def priority(file):
            target = args.root / "models" / file["directory"] / file["name"]
            return (target.exists(), file["name"].endswith(".safetensors"),
                    file["name"].startswith("model-experts"), file["name"])
        pacer = DownloadPacer()
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            result = list(pool.map(lambda f: stage(args.root, f, pacer), sorted(files, key=priority)))
        receipt = {"completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": result}
        temp = private / "verified.json.tmp"
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(private / "verified.json")


if __name__ == "__main__":
    main()
