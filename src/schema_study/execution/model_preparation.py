"""Explicit, bounded acquisition and verification of the approved Qwen snapshot.

No Transformers or neural framework is imported by this module. Acquisition is
an explicit CLI operation; loading/token counting never invokes it.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request

MODEL_ID = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SMALL_FILES = frozenset({"LICENSE", "README.md", ".gitattributes", "config.json",
    "generation_config.json", "merges.txt", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json"})
WEIGHT_FILES = frozenset(f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6))
FILES = SMALL_FILES | WEIGHT_FILES
TOKENIZER_FILES = frozenset({"config.json", "generation_config.json", "merges.txt",
    "tokenizer.json", "tokenizer_config.json", "vocab.json"})
MAX_BYTES = 20_000_000_000


def digest_json(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def expected_manifest(metadata: dict) -> dict:
    if metadata.get("id") != MODEL_ID or metadata.get("sha") != REVISION:
        raise ValueError("Upstream model/revision differs from the approved snapshot")
    rows = metadata.get("siblings", [])
    if len(rows) != len(FILES) or {r["rfilename"] for r in rows} != FILES:
        raise ValueError("Unexpected upstream inventory; manual review required")
    files = []
    for row in sorted(rows, key=lambda r: r["rfilename"]):
        size = row["size"]
        if type(size) is not int or not 0 < size <= MAX_BYTES:
            raise ValueError("Invalid file size")
        lfs = row.get("lfs")
        checksum = lfs["sha256"] if lfs else row["blobId"]
        if len(checksum) != (64 if lfs else 40) or any(c not in "0123456789abcdef" for c in checksum):
            raise ValueError("Invalid upstream digest")
        if lfs and lfs["size"] != size:
            raise ValueError("LFS size mismatch")
        files.append({"name": row["rfilename"], "bytes": size,
                      "upstream_algorithm": "sha256" if lfs else "git_blob_sha1",
                      "upstream_digest": checksum})
    total = sum(f["bytes"] for f in files)
    if total > MAX_BYTES:
        raise ValueError("Snapshot exceeds acquisition byte bound")
    return {"format": "qwen-preparation-v1", "model_id": MODEL_ID, "revision": REVISION,
            "files": files, "expected_bytes": total, "max_bytes": MAX_BYTES,
            "source": f"https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}?blobs=true"}


def validate_manifest(manifest: dict) -> None:
    # Reuse the strict upstream validation for persisted plans/receipts.
    siblings = []
    for f in manifest["files"]:
        r = {"rfilename": f["name"], "size": f["bytes"]}
        if f["upstream_algorithm"] == "sha256":
            r["lfs"] = {"sha256": f["upstream_digest"], "size": f["bytes"]}
        elif f["upstream_algorithm"] == "git_blob_sha1":
            r["blobId"] = f["upstream_digest"]
        else:
            raise ValueError("Unknown digest algorithm")
        siblings.append(r)
    plan = expected_manifest({"id": manifest["model_id"], "sha": manifest["revision"], "siblings": siblings})
    if manifest.get("expected_bytes") != plan["expected_bytes"] or manifest.get("format") != plan["format"]:
        raise ValueError("Manifest total/format mismatch")


def external_directory(path: Path) -> Path:
    path = path.absolute()
    for parent in (path, *path.parents):
        if parent.is_symlink() or (parent / ".git").exists():
            raise ValueError("Assets must be outside Git worktrees and symlink paths")
    return path


def verify_file(path: Path, spec: dict) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"File missing, symlinked or wrong size: {spec['name']}")
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {spec['bytes']}\0".encode()) if spec["upstream_algorithm"] == "git_blob_sha1" else None
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
            if blob is not None:
                blob.update(chunk)
    actual = sha.hexdigest() if blob is None else blob.hexdigest()
    if actual != spec["upstream_digest"]:
        raise ValueError(f"Upstream checksum mismatch: {spec['name']}")
    return {**spec, "sha256": sha.hexdigest(), "verified": True}


@contextlib.contextmanager
def destination_lock(directory: Path):
    directory = external_directory(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".acquisition.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield directory
    finally:
        os.close(fd)


def download_one(directory: Path, spec: dict, deadline: float) -> dict:
    target = directory / spec["name"]
    if target.exists() or target.is_symlink():
        return {**verify_file(target, spec), "acquisition": "reused"}
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{spec['name']}"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".partial-", delete=False) as output:
            temporary = Path(output.name)
            request = urllib.request.Request(url, headers={"User-Agent": "schema-study-checkpoint-preparation/1"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("Non-HTTPS redirect")
                count = 0
                while True:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Acquisition elapsed-time bound reached")
                    chunk = response.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > spec["bytes"]:
                        raise ValueError("Response exceeds expected size")
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        result = verify_file(temporary, spec)
        os.link(temporary, target)  # Atomic publication without replacing any file.
        return {**result, "acquisition": "downloaded"}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_structure(directory: Path) -> dict:
    config = json.loads((directory / "config.json").read_text())
    tokenizer = json.loads((directory / "tokenizer_config.json").read_text())
    if config.get("model_type") != "qwen3" or config.get("quantization_config") or config.get("auto_map") or tokenizer.get("auto_map"):
        raise ValueError("Unexpected model type, quantization or remote code")
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != WEIGHT_FILES:
        raise ValueError("Weight index differs from approved inventory")
    return {"model_type": config["model_type"], "indexed_parameters": len(index["weight_map"]),
            "tensor_bytes": index["metadata"]["total_size"], "remote_code_required": False}


def acquire(manifest: dict, directory: Path, max_seconds: int = 2700) -> dict:
    validate_manifest(manifest)
    if not 1 <= max_seconds <= 3600:
        raise ValueError("Acquisition requires a 1–3600 second bound")
    with destination_lock(directory) as directory:
        unknown = {p.name for p in directory.iterdir()} - FILES - {".acquisition.lock", "checkpoint_manifest.json"}
        if unknown:
            raise ValueError("Destination has unreviewed files/partial download")
        missing_bytes = sum(f["bytes"] for f in manifest["files"] if not (directory / f["name"]).exists())
        if shutil.disk_usage(directory).free < missing_bytes + 2_000_000_000:
            raise ValueError("Insufficient filesystem headroom; also check user quota before acquisition")
        deadline = time.monotonic() + max_seconds
        rows = []
        # Tokenizer files first; failures remain explicit, never a completed receipt.
        for spec in sorted(manifest["files"], key=lambda f: (f["name"] in WEIGHT_FILES, f["name"])):
            rows.append(download_one(directory, spec, deadline))
            print(json.dumps({"verified_file": spec["name"], "bytes": spec["bytes"]}), flush=True)
        receipt = {**manifest, "files": rows, "status": "verified", "checkpoint_path": str(directory),
                   "plan_sha256": digest_json(manifest), "structure": verify_structure(directory)}
        receipt_path = directory / "checkpoint_manifest.json"
        if receipt_path.is_symlink():
            raise ValueError("Receipt must not be a symlink")
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt


def verify_snapshot(manifest: dict, directory: Path, tokenizer_only: bool = False) -> list[dict]:
    validate_manifest(manifest)
    directory = external_directory(directory)
    selected = TOKENIZER_FILES if tokenizer_only else FILES
    rows = [verify_file(directory / f["name"], f) for f in manifest["files"] if f["name"] in selected]
    for row in rows:
        original = next(f for f in manifest["files"] if f["name"] == row["name"])
        if original.get("sha256") and original["sha256"] != row["sha256"]:
            raise ValueError("Recorded local SHA-256 differs from file")
    if not tokenizer_only:
        verify_structure(directory)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("metadata", type=Path)
    plan.add_argument("output", type=Path)
    for name in ("acquire", "verify"):
        item = sub.add_parser(name)
        item.add_argument("manifest", type=Path)
        item.add_argument("directory", type=Path)
    args = parser.parse_args()
    data = json.loads((args.metadata if args.command == "plan" else args.manifest).read_text())
    if args.command == "plan":
        with args.output.open("x") as stream:
            json.dump(expected_manifest(data), stream, indent=2)
    elif args.command == "acquire":
        acquire(data, args.directory)
    else:
        print(json.dumps({"status": "verified", "files": verify_snapshot(data, args.directory)}, indent=2))


if __name__ == "__main__":
    main()
