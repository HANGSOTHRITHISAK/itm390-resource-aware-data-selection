# Load official dataset files at explicit commits, checking exact byte hashes.

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from urllib.request import urlopen


# Hash a dataset file in chunks so memory use stays bounded.
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Return a verified cached file or download that file at the specified revision.
def pinned_file(repository: str, revision: str, spec: dict, cache: Path) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("dataset revision must be a full 40-character commit hash")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or any(part in (".", "..") for part in repository.split("/")):
        raise ValueError("invalid dataset repository")
    relative = PurePosixPath(spec["path"])
    if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
        raise ValueError("invalid dataset file path")
    if not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]):
        raise ValueError("dataset file requires a SHA-256 checksum")
    path = cache / repository / revision / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".partial")
        try:
            url = f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{relative}"
            with urlopen(url, timeout=60) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            if file_sha256(partial) != spec["sha256"]:
                raise ValueError(f"dataset checksum mismatch: {repository}/{relative}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    if file_sha256(path) != spec["sha256"]:
        raise ValueError(f"cached dataset checksum mismatch: {repository}/{relative}")
    return path


# Return the audit inputs and source lock for MetaMathQA and the two GSM8K splits.
def load_official(lock: dict, cache: Path) -> tuple[dict, dict]:
    meta, gsm = lock["metamath"], lock["gsm8k"]
    if meta["repository"] != "meta-math/MetaMathQA" or gsm["repository"] != "openai/gsm8k":
        raise ValueError("M2 requires the official MetaMathQA and GSM8K repositories")
    if meta["config"] != "default" or meta["split"] != "train" or gsm["config"] != "main":
        raise ValueError("M2 requires MetaMathQA train and GSM8K main")
    if len(meta["files"]) != 1 or len(gsm["files"]) != 2 or {f["split"] for f in gsm["files"]} != {"train", "test"}:
        raise ValueError("the source lock must cover MetaMathQA and both GSM8K splits")
    if meta["files"][0]["path"] != "MetaMathQA-395K.json" or meta["files"][0]["format"] != "json":
        raise ValueError("the source lock must identify the official MetaMathQA JSON file")
    if any(f["path"] != f"main/{f['split']}-00000-of-00001.parquet" or f["format"] != "parquet" for f in gsm["files"]):
        raise ValueError("the source lock must identify GSM8K main split files correctly")
    spec = meta["files"][0]
    path = pinned_file(meta["repository"], meta["revision"], spec, cache)
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("MetaMathQA must be a JSON array of records")
    # Load PyArrow here so synthetic audits need no Parquet dependency.
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise ValueError('install the optional audit extra: pip install -e ".[audit]"') from error
    data = {"metamath": rows}
    for spec in gsm["files"]:
        path = pinned_file(gsm["repository"], gsm["revision"], spec, cache)
        # Exclude answers so source review uses only questions.
        data[f"gsm8k_{spec['split']}"] = parquet.read_table(path, columns=["question"]).to_pylist()
    return data, lock
