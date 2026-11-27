# Evaluate the base model and nine saved adapters on the official GSM8K test split.
"""Authorized frozen GSM8K test evaluation, resumable at original batch boundaries."""

import argparse
import gc
import json
import os
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
import traceback
from uuid import uuid4

from .audit import family_id, fingerprint
from .evaluation_protocol import evaluate_frozen, score_frozen
from .nine_run import OLD
from .pilot import adapter_inventory, verify_local_files
from .primary import gpu_temperature
from .random_pilot import MODEL, PilotTokenizer, environment, numeric_answer, read
from .readiness import ROOT, write_new
from .sources import file_sha256


OUTPUT = ROOT / "artifacts/official-test-evaluation-01"
EXTENSION = ROOT / "artifacts/nine-run-extension-01"
PROTOCOL = ROOT / "docs/evaluation-protocol-v1.json"
NAMES = ("random-a", "random-b", "random-c", "minilm-a", "minilm-b", "minilm-c",
         "rds-plus-a", "rds-plus-b", "rds-plus-c", "base")


# Flush a complete JSON record to a temporary file before publishing it at the final path.
def atomic_new(path, value):
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


# Return the 1,319 test questions in file order with normalized numeric references.
def test_rows(path):
    import pyarrow.parquet as pq

    records = pq.read_table(path, columns=["question", "answer"], use_threads=False).to_pylist()
    if len(records) != 1319:
        raise ValueError("official GSM8K test must contain 1319 rows")
    result = []
    for index, row in enumerate(records):
        reference = numeric_answer(row["answer"].rsplit("####", 1)[1])
        if reference is None:
            raise ValueError("unparseable official reference")
        result.append({"family_id": family_id("gsm8k-test", row["question"]),
                       "test_index": index, "question": row["question"], "reference": reference})
    if len({row["family_id"] for row in result}) != 1319:
        raise ValueError("duplicate official test identities")
    return result


# Fingerprint the evaluation source files so resumed batches use the same code.
def code_hashes():
    return {name: file_sha256(Path(__file__).with_name(name)) for name in
            ("official_test.py", "evaluation_protocol.py", "evaluate_pilot.py",
             "evaluation_diagnostics.py", "random_pilot.py")}


# Verify checkpoints, protocol and dataset, then create or check the shared evaluation manifest.
def preflight():
    config = read(EXTENSION / "config.json")
    protocol = read(PROTOCOL)
    analysis = read(EXTENSION / "nine-run-comparison.json")
    if (analysis["status"] != "nine_runs_verified_development_analysis_frozen"
            or fingerprint(protocol) != config["evaluation_sha256"]
            or fingerprint(config) != analysis["protocol_sha256"]
            or fingerprint(environment()) != config["environment_sha256"]):
        raise ValueError("frozen protocol, analysis or environment differs")
    verify_local_files(MODEL, protocol["pins"])
    checkpoints = {}
    for name in NAMES[:-1]:
        run = ROOT / analysis["runs"][name]["directory"]
        reload = read(run / "adapter-reload.json")
        hashes = adapter_inventory(run / "adapter")["files"]
        if not reload["reload_verified"] or hashes != reload["files"] or hashes != analysis["runs"][name]["checkpoint_hashes"]:
            raise ValueError("checkpoint hash mismatch: " + name)
        checkpoints[name] = {"path": (run / "adapter").relative_to(ROOT).as_posix(), "files": hashes}
    # Reuse the recorded source-family exclusions. No new corpus overlap scan.
    inventory = read(ROOT / "artifacts/m3b-assignment-review-v1/assignments.json")
    review = read(ROOT / "docs/m3b-assignment-review.json")
    if fingerprint(inventory) != review["assignment_review_sha256"]:
        raise ValueError("preserved assignment audit binding differs")
    draft = read(ROOT / "artifacts/m3a-draft.json")
    if fingerprint(draft) != config["proposal_sha256"]:
        raise ValueError("accepted pool changed")
    reserved = draft["query"] + draft["development"]
    if not all(item.startswith("gsm8k-train:") for item in reserved):
        raise ValueError("reserved families are not GSM8K train")
    for name in NAMES[:-1]:
        parent = OLD if name in read(OLD / "config.json")["runs"] else EXTENSION
        manifest = read(parent / f"{name}.json")
        if not set(manifest["selected_ids"]) <= set(draft["candidate_example_ids"]):
            raise ValueError("run trained outside the accepted pool")
    gsm = read(ROOT / "docs/dataset-sources.json")["gsm8k"]
    spec, = [item for item in gsm["files"] if item["split"] == "test"]
    source = ROOT / "data/pinned" / gsm["repository"] / gsm["revision"] / spec["path"]
    if file_sha256(source) != spec["sha256"]:
        raise ValueError("official test file hash mismatch")
    probes = test_rows(source)
    import torch

    if torch.cuda.get_device_name() != config["device"]:
        raise ValueError("GPU differs from the validated hardware")
    manifest = {
        "authorization": "Final held-out GSM8K test evaluation, 2026-11-22",
        "models": list(NAMES), "checkpoints": checkpoints, "protocol": protocol,
        "protocol_sha256": fingerprint(protocol), "environment_sha256": fingerprint(environment()),
        "analysis_sha256": fingerprint(analysis), "test_file": source.relative_to(ROOT).as_posix(),
        "test_file_sha256": spec["sha256"], "test_revision": gsm["revision"],
        "questions": len(probes), "test_order": "pinned official Parquet row order",
        "test_rows_sha256": fingerprint(probes), "code_sha256": code_hashes(),
        "device": config["device"], "thermal_stop_c": config["thermal_stop_c"],
        "vram_headroom_bytes": config["vram_headroom_bytes"],
        "resumption": "Atomic full-batch commits, fixed groups of four including final three; completed batches are validated and skipped.",
        "isolation_evidence": "Accepted audited GSM-origin pool and reserved train families retained. Test questions previously used only for exclusion auditing, not model selection or tuning. Historical behavior cannot be proven solely by hashes.",
    }
    if OUTPUT.exists():
        if manifest != read(OUTPUT / "manifest.json"):
            raise ValueError("evaluation inputs differ from the frozen official-test manifest")
    else:
        OUTPUT.mkdir()
        write_new(OUTPUT / "manifest.json", manifest)
        write_new(OUTPUT / "preflight.json", {"status": "passed", "adapter_checkpoints_verified": 9,
                  "base_files_verified": True, "test_questions": len(probes),
                  "development_analysis_frozen": True, "manifest_sha256": fingerprint(manifest)})
    return manifest, probes


# Check the saved questions, scores and stopping tokens against this batch's expected slice.
def validate_batch(data, probes, index, manifest):
    expected = probes[index * 4:index * 4 + 4]
    if data["manifest_sha256"] != fingerprint(manifest) or data["batch_index"] != index or len(data["predictions"]) != len(expected):
        raise ValueError("saved batch binding mismatch")
    for row, probe in zip(data["predictions"], expected, strict=True):
        if any(row[key] != value for key, value in probe.items()) or score_frozen(row) != row:
            raise ValueError("saved batch question or scoring mismatch")
        tokens = row["generated_token_ids"]
        eos = manifest["protocol"]["eos_token_id"]
        if (len(tokens) != row["output_tokens"] or not 1 <= len(tokens) <= 192
                or row["eos"] != (tokens[-1] == eos) or eos in tokens[:-1]
                or row["generation_cap"] != (not row["eos"] and len(tokens) == 192)
                or not (row["eos"] or row["generation_cap"])):
            raise ValueError("saved batch completion boundary mismatch")


# Reassemble one model's 330 batches and compute metrics over all 1,319 questions.
def finish_model(folder, manifest, probes):
    batches = [read(folder / "batches" / f"{index:04d}.json") for index in range(330)]
    for index, data in enumerate(batches):
        validate_batch(data, probes, index, manifest)
    rows = [row for data in batches for row in data["predictions"]]
    if len(rows) != 1319:
        raise ValueError("incomplete model evaluation")
    correct = sum(row["correct"] for row in rows)
    metrics = {
        "status": "succeeded", "correct": correct, "total": 1319, "accuracy": correct / 1319,
        "invalid_answers": sum(row["prediction"] is None for row in rows),
        "generation_cap_hits": sum(row["generation_cap"] for row in rows),
        "eos_completions": sum(row["eos"] for row in rows),
        "generation_seconds": sum(data["timing"]["generation_seconds"] for data in batches),
        "peak_allocated_bytes": max(data["timing"]["peak_allocated_bytes"] for data in batches),
        "peak_reserved_bytes": max(data["timing"]["peak_reserved_bytes"] for data in batches),
        "manifest_sha256": fingerprint(manifest), "prediction_batches": 330,
    }
    if (folder / "completion.json").exists():
        if read(folder / "completion.json") != metrics:
            raise ValueError("model completion differs from saved batches")
    else:
        atomic_new(folder / "completion.json", metrics)
    return metrics, rows


# Summarize variation across training seeds and compare predictions on the same questions.
def final_analysis(manifest, probes):
    analysis = read(EXTENSION / "nine-run-comparison.json")
    results, predictions = {}, {}
    for name in NAMES:
        results[name], predictions[name] = finish_model(OUTPUT / name, manifest, probes)
        if name != "base":
            results[name] = {**results[name], "development_accuracy": analysis["runs"][name]["accuracy"],
                             "test_minus_development_percentage_points": 100 * (results[name]["accuracy"] - analysis["runs"][name]["accuracy"])}
    methods = {}
    for method in ("random", "minilm", "rds-plus"):
        # The sample standard deviation uses three run accuracies, one for each seed.
        values = [results[f"{method}-{seed}"]["accuracy"] for seed in ("a", "b", "c")]
        methods[method] = {"mean_accuracy": mean(values), "sample_sd": stdev(values), "min": min(values), "max": max(values),
                           "mean_minus_base_percentage_points": 100 * (mean(values) - results["base"]["accuracy"])}
    pairs = {}
    comparisons = [(f"{method}-{seed}", "base") for method in ("random", "minilm", "rds-plus") for seed in ("a", "b", "c")]
    comparisons += [(f"{left}-{seed}", f"{right}-{seed}") for left, right in
                    (("random", "minilm"), ("random", "rds-plus"), ("minilm", "rds-plus")) for seed in ("a", "b", "c")]
    # Compare aligned rows so each disagreement describes a single question.
    for left, right in comparisons:
        a, b = predictions[left], predictions[right]
        pairs[f"{left}_vs_{right}"] = {
            "both_correct": sum(x["correct"] and y["correct"] for x, y in zip(a, b)),
            "both_incorrect": sum(not x["correct"] and not y["correct"] for x, y in zip(a, b)),
            "left_only_correct": sum(x["correct"] and not y["correct"] for x, y in zip(a, b)),
            "right_only_correct": sum(not x["correct"] and y["correct"] for x, y in zip(a, b)),
        }
    summary = {"status": "all_ten_evaluations_complete", "models": results, "methods": methods, "paired_counts": pairs,
               "total_generation_seconds": sum(row["generation_seconds"] for row in results.values()),
               "limitations": ["Three seeds, shared test questions; descriptive differences do not establish significance.",
                               "One token budget, unequal optimizer steps and supervised-token counts.",
                               "Nine-run reduction awaits instructor acceptance; development informed protocol design.",
                               "Timing excludes interrupted unfinished batches; session records preserve interruption overhead."]}
    if not (OUTPUT / "summary.json").exists():
        atomic_new(OUTPUT / "summary.json", summary)
    atomic_new(OUTPUT / "verification.json", {"status": "passed", "models": 10, "predictions": 13190,
               "unique_ordered_rows_per_model": 1319, "manifest_sha256": fingerprint(manifest),
               "summary_sha256": fingerprint(summary), "frozen_code_and_environment_checked": True})


# Resume evaluation at the first missing batch for each model and summarize completed results.
def run():
    import ctypes
    import msvcrt
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    manifest, probes = preflight()
    lock = (OUTPUT / "worker.lock").open("a+b")
    lock.write(b"0"); lock.flush(); lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    session = OUTPUT / "sessions" / uuid4().hex
    session.mkdir(parents=True)
    write_new(session / "started.json", {"pid": os.getpid(), "manifest_sha256": fingerprint(manifest)})
    started = perf_counter()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if (OUTPUT / "verification.json").exists():
            return
        torch.set_num_threads(2)
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction((free - manifest["vram_headroom_bytes"]) / total)
        tokenizer = PilotTokenizer()
        for name in NAMES:
            folder = OUTPUT / name
            batches = folder / "batches"
            batches.mkdir(parents=True, exist_ok=True)
            # Validate the saved prefix of batches before using its length as the restart position.
            completed = sorted(batches.glob("*.json"))
            for index, path in enumerate(completed):
                if path.name != f"{index:04d}.json":
                    raise ValueError("batch files must be a contiguous original-order prefix")
                validate_batch(read(path), probes, index, manifest)
            if len(completed) == 330:
                finish_model(folder, manifest, probes)
                continue
            load_started = perf_counter()
            model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False,
                                                        torch_dtype=torch.float16, device_map={"": 0})
            if name != "base":
                model = PeftModel.from_pretrained(model, ROOT / manifest["checkpoints"][name]["path"])
            model.eval()
            torch.cuda.reset_peak_memory_stats()
            write_new(session / f"{name}-load.json", {"seconds": perf_counter() - load_started,
                      "resume_batch": len(completed), "pid": os.getpid()})
            print(name, "starting at batch", len(completed), flush=True)
            missing = probes[len(completed) * 4:]
            for index, (rows, timing) in enumerate(evaluate_frozen(model, tokenizer, missing, manifest["protocol"], float("inf")),
                                                 len(completed)):
                temperature = gpu_temperature()
                if temperature >= manifest["thermal_stop_c"]:
                    raise RuntimeError("GPU thermal limit reached")
                data = {"manifest_sha256": fingerprint(manifest), "batch_index": index,
                        "predictions": rows, "timing": timing, "gpu_temp_c": temperature}
                validate_batch(data, probes, index, manifest)
                atomic_new(batches / f"{index:04d}.json", data)
            metrics, _ = finish_model(folder, manifest, probes)
            print(name, "complete", metrics["correct"], "/", metrics["total"], flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        final_analysis(manifest, probes)
        write_new(session / "terminal.json", {"status": "succeeded", "wall_seconds": perf_counter() - started})
    except BaseException as error:
        write_new(session / "terminal.json", {"status": "failed", "wall_seconds": perf_counter() - started,
                  "error": repr(error), "traceback": traceback.format_exc()})
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run"))
    args = parser.parse_args()
    if args.action == "preflight":
        manifest, _ = preflight()
        print("Preflight passed:", len(manifest["checkpoints"]), "adapters; 1319 official questions; frozen protocol intact.")
    else:
        run()
