# Prepare training examples, loss labels and token counts using the supplied tokenizer.
"""CPU-only preparation for a future Random pilot. No trainer or ML imports.

Token IDs come from an explicitly supplied tokenizer, not invented Qwen counts.
Test tokenizers/adapter bytes demonstrate engineering contracts only.
"""
from pathlib import Path, PurePosixPath
import re

from .audit import fingerprint
from .readiness import ROOT, exact_keys, integer, sha
from .sources import file_sha256


# Check pinned revisions and file names and return a fingerprint of the model specification.
def validate_pins(pins):
    exact_keys(pins, {"model_repository", "model_revision", "tokenizer_repository",
                      "tokenizer_revision", "files"}, "model/tokenizer pins")
    if pins["model_repository"] != "Qwen/Qwen3-0.6B-Base":
        raise ValueError("model substitution forbidden")
    if not isinstance(pins["tokenizer_repository"], str) or not pins["tokenizer_repository"].strip():
        raise ValueError("tokenizer repository is unresolved")
    for key in ("model_revision", "tokenizer_revision"):
        if not isinstance(pins[key], str) or not re.fullmatch(r"[0-9a-f]{40}", pins[key]):
            raise ValueError(f"{key}: immutable revision required")
    if not isinstance(pins["files"], dict) or not pins["files"]:
        raise ValueError("explicit tokenizer/config/weight file checksums required")
    for path, digest in pins["files"].items():
        relative = PurePosixPath(path)
        if relative.is_absolute() or ".." in relative.parts or "\\" in path or ":" in path or not relative.parts:
            raise ValueError("pins require relative safe file paths")
        sha(digest, "pinned file")
    if (not {"config.json", "tokenizer_config.json", "tokenizer.json"} <= pins["files"].keys()
            or not any(name.endswith(".safetensors") for name in pins["files"])):
        raise ValueError("pin model config, tokenizer assets and all weight files")
    return fingerprint(pins)


def verify_local_files(directory, pins):
    """Explicit opt-in hash verification; never download or load weights."""
    validate_pins(pins)
    directory = Path(directory).resolve()
    if not directory.is_relative_to(ROOT):
        raise ValueError("model artifacts must remain repository-local")
    for name, expected in pins["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or file_sha256(path) != expected:
            raise ValueError(f"local provenance mismatch: {name}")
    index = directory / "model.safetensors.index.json"
    if index.exists():
        import json
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        if "model.safetensors.index.json" not in pins["files"] or not shards <= pins["files"].keys():
            raise ValueError("weight index references unpinned shards")


# Check that serialization, padding and masking settings match the supported token policy.
def validate_tokens(policy):
    exact_keys(policy, {"serialization", "question_prefix", "answer_prefix", "eos_token_id", "pad_token_id",
                        "max_length", "mask_prompt", "budget_unit", "packing", "truncation", "prefix_rule"}, "token policy")
    if any(v is None for v in policy.values()):
        raise ValueError("token policy is unresolved")
    supported = {"serialization": "segmented_prefixes_v1", "budget_unit": "forward_nonpadding_tokens_each_exposure",
                 "packing": "disabled", "truncation": "reject", "prefix_rule": "nearest_complete_record_prefix"}
    if any(policy[k] != v for k, v in supported.items()):
        raise ValueError("unsupported policy: needs a reviewed implementation, no fallback")
    for key in ("question_prefix", "answer_prefix"):
        if not isinstance(policy[key], str) or not policy[key]:
            raise ValueError("explicit nonempty prompt prefixes required")
    for key in ("eos_token_id", "pad_token_id"):
        integer(policy[key], key, 0)
    integer(policy["max_length"], "max_length", 1)
    if type(policy["mask_prompt"]) is not bool:
        raise ValueError("mask_prompt must be an explicit boolean")


# Turn one question and response into model inputs and next-token training labels.
def encode_row(row, tokenizer, policy):
    validate_tokens(policy)
    for key in ("id", "query", "response"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"nonempty {key} required")
    # Encode prompt and response separately so their boundary is known when masking labels.
    prompt = tokenizer.encode(policy["question_prefix"] + row["query"] + policy["answer_prefix"], add_special_tokens=False)
    response = tokenizer.encode(row["response"], add_special_tokens=False)
    if not prompt or not response or any(type(t) is not int or t < 0 for t in prompt + response):
        raise ValueError("invalid tokenizer output")
    if policy["eos_token_id"] in prompt + response:
        raise ValueError("unexpected EOS before explicit EOS append")
    ids = prompt + response + [policy["eos_token_id"]]
    if len(ids) > policy["max_length"]:
        raise ValueError("overlength example; do not truncate or replace pool IDs")
    # A label of -100 removes that position from the loss while keeping the token in the input.
    labels = ([-100] * len(prompt) if policy["mask_prompt"] else prompt.copy()) + response + [policy["eos_token_id"]]
    return {"id": row["id"], "input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


# Pad each row on the right, masking padding in both attention and loss.
def collate_right(rows, policy):
    validate_tokens(policy)
    if not rows:
        raise ValueError("empty batch")
    width = max(len(row["input_ids"]) for row in rows)
    return {key: [row[key] + [pad] * (width - len(row[key])) for row in rows]
            for key, pad in (("input_ids", policy["pad_token_id"]), ("attention_mask", 0), ("labels", -100))}


def exposure_counts(batches):
    """Count every presented exposure, including repeats; padding is separate."""
    presented = supervised = padded = 0
    for batch in batches:
        for mask, labels in zip(batch["attention_mask"], batch["labels"], strict=True):
            if len(mask) != len(labels) or any(type(m) is not int or m not in (0, 1) for m in mask):
                raise ValueError("invalid batch accounting")
            if any(m == 0 and label != -100 for m, label in zip(mask, labels)):
                raise ValueError("padding must be loss-masked")
            presented += sum(mask)
            padded += len(mask) - sum(mask)
            # Standard causal LM loss shifts labels; first position is never a target.
            supervised += sum(m == 1 and label != -100 for m, label in list(zip(mask, labels))[1:])
    return {"forward_nonpadding_tokens": presented, "supervised_target_tokens": supervised, "padding_tokens": padded}

# Check that development probes are unique members of the reserved development set.
def validate_development_families(families, draft):
    if (not isinstance(families, list) or not families or not all(isinstance(f, str) for f in families)
            or len(set(families)) != len(families) or not set(families) <= set(draft["development"])):
        raise PermissionError("only distinct reserved development families may be evaluated")


def adapter_inventory(directory):
    """Checksum adapter checkpoint files."""
    directory = Path(directory).resolve()
    if not directory.is_relative_to(ROOT):
        raise ValueError("checkpoint must be repository-local")
    names = ("adapter_config.json", "adapter_model.safetensors")
    if any(not (directory / name).is_file() for name in names):
        raise ValueError("incomplete adapter checkpoint")
    return {"schema_version": "itm390-adapter-inventory-v1", "files": {n: file_sha256(directory / n) for n in names},
            "reload_verified": False, "resume_verified": False}