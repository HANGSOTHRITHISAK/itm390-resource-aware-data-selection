# Run a small seeded Random-selection pilot before the larger method comparison.
"""Prepare and execute the bounded ITM 390 Random LoRA development pilot."""

import argparse
from contextlib import nullcontext
from fractions import Fraction
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import re
from time import perf_counter
import traceback

from .audit import family_id, fingerprint
from .pilot import (
    adapter_inventory, collate_right, encode_row, exposure_counts,
    validate_development_families, verify_local_files,
)

from .readiness import ROOT, write_new
from .selection import Example, random_order
from .sources import file_sha256


REPOSITORY = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
PINNED = ROOT / "data/pinned"
MODEL = PINNED / REPOSITORY / REVISION
ASSETS = ("config.json", "generation_config.json", "merges.txt", "model.safetensors",
          "tokenizer.json", "tokenizer_config.json", "vocab.json")
# Separate seeds control the training subset, model training and development probe selection.
SELECTION_SEED, TRAINING_SEED, DEVELOPMENT_SEED = 39010, 39011, 39012
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
NUMERIC_LINE = re.compile(rf"\s*\$?({NUMBER}(?:\s*/\s*{NUMBER})?)\.?\s*")
FINAL_MARKER = re.compile(r"####|\b(?:the )?(?:final )?answer is\s*:?|\b(?:final )?answer\s*:", re.I)


# Read a saved experiment artifact as JSON.
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numeric_answer(text):
    """Parse the last explicit final-answer field or a standalone last line."""
    lines = FINAL_MARKER.split(text)[-1].strip().splitlines()
    if not lines:
        return None
    line = lines[0] if FINAL_MARKER.search(text) else lines[-1]
    match = NUMERIC_LINE.fullmatch(line)
    if not match:
        return None
    parts = match[1].replace(",", "").split("/")
    # Exact fractions give equivalent decimals and ratios the same answer string.
    try:
        value = Fraction(parts[0].strip())
        return str(value if len(parts) == 1 else value / Fraction(parts[1].strip()))
    except (ValueError, ZeroDivisionError):
        return None


class PilotTokenizer:
    """Use the pinned fast tokenizer directly, without importing the trainer."""

    # Load the local tokenizer with explicit special-token handling.
    def __init__(self):
        from tokenizers import Tokenizer

        self.backend = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        if self.backend.padding is not None or self.backend.truncation is not None:
            raise ValueError("unexpected implicit tokenizer padding or truncation")
        config = read(MODEL / "tokenizer_config.json")
        self.eos = self.backend.token_to_id(config["eos_token"])
        self.pad = self.backend.token_to_id(config["pad_token"])
        if self.eos is None or self.pad is None:
            raise ValueError("pinned tokenizer is missing EOS or padding IDs")

    # Return token IDs using the caller's choice of special-token handling.
    def encode(self, text, *, add_special_tokens=False):
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids


# Resolve the pinned training split and check its checksum before use.
def source_path(lock, name):
    dataset = lock[name]
    spec, = [file for file in dataset["files"] if file.get("split", "train") == "train"]
    path = PINNED / dataset["repository"] / dataset["revision"] / spec["path"]
    if file_sha256(path) != spec["sha256"]:
        raise ValueError(f"pinned dataset checksum mismatch: {path}")
    return path, spec["sha256"]


# Read the draft assignment and return the three items expected by the experiment callers.
def experiment_sources():
    draft = read(ROOT / "artifacts/m3a-draft.json")
    return {}, draft, {}


# Capture the runtime and package versions used to check a prepared run.
def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {d.metadata["Name"].lower(): d.version for d in metadata.distributions()}}


# Prepare 128 training examples and 32 reserved development probes with independent seeds.
def prepare(output):
    started = perf_counter()
    _, draft, _ = experiment_sources()
    from ijson import items
    import pyarrow.parquet as pq

    lock = read(ROOT / "docs/dataset-sources.json")
    raw_path, raw_hash = source_path(lock, "metamath")
    gsm_path, gsm_hash = source_path(lock, "gsm8k")
    ids = [item.id for item in random_order(
        (Example(identifier, 1) for identifier in draft["candidate_example_ids"]),
        SELECTION_SEED,
    )[:128]]
    wanted = set(ids)
    if any(not identifier.endswith(":1") for identifier in ids):
        raise ValueError("unexpected identical-record occurrence in accepted IDs")
    excluded = set(draft["query"] + draft["development"] + draft["few_shot"])
    rows = {}
    with raw_path.open("rb") as stream:
        for row in items(stream, "item", use_float=True):
            identifier = f"metamath:{fingerprint(row)}:1"
            if identifier in wanted:
                family = family_id("gsm8k-train", row["original_question"])
                if identifier in rows or family in excluded or not row["type"].startswith("GSM_"):
                    raise ValueError(f"unexpected source or family for {identifier}")
                rows[identifier] = {"id": identifier, "query": row["query"], "response": row["response"]}
    if rows.keys() != wanted:
        raise ValueError("selected IDs did not resolve in pinned MetaMathQA")

    tokenizer = PilotTokenizer()
    token_policy = {
        "serialization": "segmented_prefixes_v1", "question_prefix": "Question: ",
        "answer_prefix": "\nAnswer: ", "eos_token_id": tokenizer.eos,
        "pad_token_id": tokenizer.pad, "max_length": 2048, "mask_prompt": True,
        "budget_unit": "forward_nonpadding_tokens_each_exposure", "packing": "disabled",
        "truncation": "reject", "prefix_rule": "nearest_complete_record_prefix",
    }
    encoded = [encode_row(rows[identifier], tokenizer, token_policy) for identifier in ids]
    probe_ids = [item.id for item in random_order(
        (Example(identifier, 1) for identifier in draft["development"]), DEVELOPMENT_SEED,
    )[:32]]
    validate_development_families(probe_ids, draft)
    probes = {}
    for row in pq.read_table(gsm_path, columns=["question", "answer"], use_threads=False).to_pylist():
        family = family_id("gsm8k-train", row["question"])
        if family in probe_ids:
            answer = numeric_answer(row["answer"].rsplit("####", 1)[1])
            if family in probes or answer is None:
                raise ValueError(f"invalid development reference: {family}")
            probes[family] = {"family_id": family, "question": row["question"], "reference": answer}
    development = [probes[family] for family in probe_ids]
    config = {
        "pins": {"model_repository": REPOSITORY, "model_revision": REVISION,
                 "tokenizer_repository": REPOSITORY, "tokenizer_revision": REVISION,
                 "files": {name: file_sha256(MODEL / name) for name in ASSETS}},
        "token_policy": token_policy,
        "peft": {"method": "lora", "precision": "fp16", "quantization": "none", "rank": 8,
                 "alpha": 16, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"],
                 "optimizer": "AdamW", "learning_rate": 0.0002, "micro_batch_size": 1,
                 "gradient_accumulation": 4, "gradient_checkpointing": True},
        "evaluation": {"split": "development", "prompt": "Question: {question}\nAnswer: ",
                       "generation": {"do_sample": False, "max_new_tokens": 192},
                       "answer_extraction": "numeric_answer_v1"},
        "resource_limits": {"max_optimizer_steps": 32, "max_wall_seconds": 1200,
                            "max_attempts": 2, "vram_headroom_bytes": 512 * 1024**2},
    }
    packages = environment()
    manifest = {
        "schema_version": "itm390-pilot-inputs-v1", "method": "random",
        "selection": "first 128 IDs of seeded Random order; one exposure per ID",
        "selection_seed": SELECTION_SEED, "training_seed": TRAINING_SEED,
        "development_seed": DEVELOPMENT_SEED, "selected_ids": ids,
        "training_executed": False, "epochs": 1, "padding": "dynamic right padding",
        "inputs_sha256": fingerprint(encoded), "token_policy_sha256": fingerprint(token_policy),
        "development_sha256": fingerprint(development), "environment_sha256": fingerprint(packages),
        "source_sha256": {"metamath_train": raw_hash, "gsm8k_train": gsm_hash},
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in
                        ("random_pilot.py", "pilot.py", "selection.py")},
        "tokens_per_pass": sum(len(row["input_ids"]) for row in encoded),
        "maximum_selected_length": max(len(row["input_ids"]) for row in encoded),
        "preparation_seconds": perf_counter() - started,
    }
    output.mkdir()
    for name, value in (("config", config), ("inputs", encoded), ("input-manifest", manifest),
                        ("development", development), ("environment", packages)):
        write_new(output / f"{name}.json", value)
    print(f"Prepared {len(ids)} examples, {manifest['tokens_per_pass']} tokens, "
          f"longest {manifest['maximum_selected_length']}", flush=True)


# Generate one completion per development question and optionally log its parsed answer.
def evaluate(model, tokenizer, development, config, deadline, predictions=None):
    import torch

    model.eval()
    outputs = []
    with torch.inference_mode():
        for probe in development:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError("pilot wall-clock limit reached during evaluation")
            prompt = config["prompt"].format(question=probe["question"])
            ids = torch.tensor([tokenizer.encode(prompt)], device="cuda")
            completion = model.generate(ids, attention_mask=torch.ones_like(ids), use_cache=True,
                                        eos_token_id=tokenizer.eos, pad_token_id=tokenizer.pad,
                                        max_time=remaining, **config["generation"])[0, ids.shape[1]:].tolist()
            if perf_counter() >= deadline:
                raise TimeoutError("pilot wall-clock limit reached during generation")
            outputs.append(completion)
            if predictions is not None:
                generated = tokenizer.backend.decode(completion, skip_special_tokens=True)
                predicted = numeric_answer(generated)
                log_record(predictions, {**probe, "generated": generated, "prediction": predicted,
                                         "correct": predicted == probe["reference"]})
    return outputs


# Append one JSON record to the experiment log.
def log_record(stream, record):
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream, flush=True)


# Train the pilot adapter and return its token exposure and development metrics.
def train(attempt, config, manifest, inputs, development, started):
    import psutil
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM

    deadline = started + config["resource_limits"]["max_wall_seconds"]
    process = psutil.Process()
    torch.manual_seed(manifest["training_seed"])
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("installed PyTorch cannot initialize CUDA")
    free, total = torch.cuda.mem_get_info()
    write_new(attempt / "device.json", {
        "name": torch.cuda.get_device_name(), "compute_capability": torch.cuda.get_device_capability(),
        "cuda": torch.version.cuda, "free_vram_bytes": free, "total_vram_bytes": total,
    })
    torch.cuda.set_per_process_memory_fraction(
        (free - config["resource_limits"]["vram_headroom_bytes"]) / total)
    torch.cuda.reset_peak_memory_stats()
    peft = config["peft"]
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[peft["precision"]]
    load = dict(local_files_only=True, trust_remote_code=False, torch_dtype=dtype, device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(MODEL, **load)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=peft["rank"],
                           lora_alpha=peft["alpha"], lora_dropout=peft["dropout"],
                           target_modules=peft["target_modules"]))
    if peft["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or any(p.dtype != torch.float32 for p in parameters):
        raise RuntimeError("expected FP32 trainable adapter parameters")
    optimizer = torch.optim.AdamW(parameters, lr=peft["learning_rate"], foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=dtype == torch.float16)
    group_size = peft["gradient_accumulation"]
    counts = {"forward_nonpadding_tokens": 0, "supervised_target_tokens": 0, "padding_tokens": 0}
    peak_rss = process.memory_info().rss
    summed_loss = 0.0
    torch.cuda.synchronize()
    step = 0
    train_start = perf_counter()
    model.train()
    with (attempt / "training.jsonl").open("x", encoding="utf-8") as log:
        for step, offset in enumerate(range(0, len(inputs), group_size), 1):
            if step > config["resource_limits"]["max_optimizer_steps"]:
                raise RuntimeError("configured optimizer step limit is smaller than frozen input pass")
            step_start = perf_counter()
            batches = [collate_right([row], config["token_policy"]) for row in inputs[offset:offset+group_size]]
            exposure = exposure_counts(batches)
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for batch in batches:
                if perf_counter() >= deadline:
                    raise TimeoutError("pilot wall-clock limit reached during training")
                target_count = exposure_counts([batch])["supervised_target_tokens"]
                tensors = {key: torch.tensor(value, device="cuda") for key, value in batch.items()}
                with torch.autocast("cuda", dtype=dtype) if dtype == torch.float16 else nullcontext():
                    loss = model(**tensors).loss
                observed = loss.item()
                if not math.isfinite(observed):
                    raise FloatingPointError("nonfinite training loss")
                # Weight each microbatch by its share of target tokens in the optimizer step.
                scaler.scale(loss * (target_count / exposure["supervised_target_tokens"])).backward()
                step_loss += observed * target_count
            scaler.unscale_(optimizer)
            gradient = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            for key in counts:
                counts[key] += exposure[key]
            summed_loss += step_loss
            peak_rss = max(peak_rss, process.memory_info().rss)
            log_record(log, {"step": step, "loss": step_loss / exposure["supervised_target_tokens"],
                             "gradient_norm": gradient, "seconds": perf_counter() - step_start,
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                             "peak_reserved_bytes": torch.cuda.max_memory_reserved(), **exposure})
    if counts["forward_nonpadding_tokens"] != manifest["tokens_per_pass"]:
        raise RuntimeError("observed training exposure differs from the frozen input pass")
    metrics = {"optimizer_steps": step, "training_seconds": perf_counter() - train_start,
               "training_loss": summed_loss / counts["supervised_target_tokens"],
               "trainable_parameters": sum(p.numel() for p in parameters), **counts,
               "training_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "training_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "training_sampled_peak_rss_bytes": peak_rss}
    write_new(attempt / "training-metrics.json", metrics)
    checkpoint = attempt / "adapter"
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer = PilotTokenizer()
    # Compare generated token IDs on two probes before and after reloading the saved weights.
    before = evaluate(model, tokenizer, development[:2], config["evaluation"], deadline)
    del optimizer, parameters, model
    torch.cuda.empty_cache()
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, **load), checkpoint)
    after = evaluate(model, tokenizer, development[:2], config["evaluation"], deadline)
    inventory = adapter_inventory(checkpoint)
    inventory.update(reload_verified=before == after, probe_family_ids=[r["family_id"] for r in development[:2]],
                     original_adapter_probe_token_ids=before, reloaded_probe_token_ids=after)
    write_new(attempt / "adapter-reload.json", inventory)
    if before != after:
        raise RuntimeError("reloaded adapter changed greedy development probe outputs")
    predictions = attempt / "development-predictions.jsonl"
    eval_started = perf_counter()
    with predictions.open("x", encoding="utf-8") as stream:
        evaluate(model, tokenizer, development, config["evaluation"], deadline, stream)
    with predictions.open(encoding="utf-8") as stream:
        results = [json.loads(line) for line in stream]
    correct = sum(row["correct"] for row in results)
    return {**metrics, "development_correct": correct, "development_total": len(results),
            "development_accuracy": correct / len(results),
            "development_parsed": sum(row["prediction"] is not None for row in results),
            "evaluation_seconds": perf_counter() - eval_started,
            "overall_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "overall_peak_reserved_bytes": torch.cuda.max_memory_reserved()}


# Verify the saved inputs, environment and source hashes before starting the pilot attempt.
def execute(output):
    started = perf_counter()
    _, draft, _ = experiment_sources()
    config, manifest, inputs, development = (
        read(output / f"{name}.json") for name in ("config", "input-manifest", "inputs", "development")
    )
    if (fingerprint(inputs) != manifest["inputs_sha256"]
            or [row["id"] for row in inputs] != manifest["selected_ids"]
            or fingerprint(development) != manifest["development_sha256"]
            or fingerprint(environment()) != manifest["environment_sha256"]
            or any(file_sha256(Path(__file__).with_name(name)) != sha
                   for name, sha in manifest["code_sha256"].items())):
        raise ValueError("prepared inputs, runtime, or code differ from freeze")
    validate_development_families([row["family_id"] for row in development], draft)
    verify_local_files(MODEL, config["pins"])
    attempt = output / "attempt-01"
    attempt.mkdir()
    write_new(attempt / "started.json", {"status": "started"})
    try:
        result = train(attempt, config, manifest, inputs, development, started)
    except BaseException as error:
        write_new(attempt / "terminal.json", {"status": "failed", "error": repr(error),
                  "traceback": traceback.format_exc(), "wall_seconds": perf_counter() - started})
        raise
    write_new(attempt / "terminal.json", {"status": "succeeded", "wall_seconds": perf_counter() - started,
                                         **result})
    print(json.dumps(result, indent=2), flush=True)


# Prepare pilot inputs or execute the saved run in the requested artifact directory.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "execute"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "artifacts") or output == ROOT / "artifacts":
        parser.error("choose a directory under repository artifacts")
    (prepare if args.action == "prepare" else execute)(output)


if __name__ == "__main__":
    main()
