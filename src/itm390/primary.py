# Compare Random and RDS+ selections by training and scoring paired LoRA adapters.
"""Freeze and run the four paired development-only PEFT conditions."""

import argparse
from collections import Counter
import math
import subprocess
from time import perf_counter
import traceback

from .audit import family_id, fingerprint
from .evaluation_protocol import evaluate_frozen
from .pilot import adapter_inventory, collate_right, exposure_counts, validate_development_families, verify_local_files
from .random_pilot import MODEL, PilotTokenizer, environment, log_record, numeric_answer, read, source_path
from .rds_plus import PILOT_CONFIG, accepted_inputs, artifact_dir, read_jsonl
from .readiness import ROOT, write_new
from .selection import Example, nearest_prefix, random_order
from .sources import file_sha256


EVALUATION = ROOT / "docs/evaluation-protocol-v1.json"
# Runs with the same letter share a training seed. Random selection has its own seeds.
TRAINING_SEEDS = {"a": 39021, "b": 39022}
RANDOM_SEEDS = {"a": 39023, "b": 39024}


# Load reserved questions from GSM8K training data in the specified development order.
def development_rows(draft):
    import pyarrow.parquet as pq

    train, _ = source_path(read(ROOT / "docs/dataset-sources.json"), "gsm8k")
    families = draft["development"]
    validate_development_families(families, draft)
    wanted = set(families)
    rows = {}
    for row in pq.read_table(train, columns=["question", "answer"], use_threads=False).to_pylist():
        family = family_id("gsm8k-train", row["question"])
        if family in wanted:
            reference = numeric_answer(row["answer"].rsplit("####", 1)[1])
            if family in rows or reference is None:
                raise ValueError(f"invalid development reference: {family}")
            rows[family] = {"family_id": family, "question": row["question"], "reference": reference}
    return [rows[family] for family in families]


# Record the selected set, training order, token counts and selection cost for one run.
def run_manifest(method, pair, selected, lengths, target, selector_seconds, common_seconds):
    training_seed = TRAINING_SEEDS[pair]
    examples = [Example(identifier, lengths[identifier][0]) for identifier in selected]
    # The selector chooses which examples to train on. The paired training seed sets their order.
    ordered = random_order(examples, training_seed)
    tokens = sum(row.token_count for row in ordered)
    return {
        "method": method, "pair": pair, "training_seed": training_seed,
        "selection_seed": RANDOM_SEEDS[pair] if method == "random" else None,
        "selected_ids": selected, "training_order_ids": [row.id for row in ordered],
        "training_examples": len(ordered), "target_input_tokens": target, "input_tokens": tokens,
        "input_token_delta": tokens - target, "supervised_tokens": sum(lengths[row.id][1] for row in ordered),
        "max_selected_length": max(row.token_count for row in ordered),
        "method_selection_seconds": selector_seconds, "shared_preprocessing_seconds": common_seconds,
        "standalone_selection_seconds": selector_seconds + common_seconds,
    }


# Verify the full-pool ranking and save four run plans before training starts.
def freeze(prepared, rds, output):
    _, draft, assignment, excluded = accepted_inputs()
    prep = read(prepared / "prepared.json")
    source = prepared / "candidates.jsonl"
    rds_start, rds_terminal, rds_selection = (read(rds / f"{name}.json")
                                               for name in ("started", "terminal", "selection"))
    if (prep["candidate_file_sha256"] != file_sha256(source)
            or prep["assignment_sha256"] != fingerprint(assignment)
            or rds_start["prepared_sha256"] != fingerprint(prep)
            or not rds_selection["full_pool"] or not rds_terminal["full_pool"]
            or rds_terminal["status"] != "succeeded"):
        raise ValueError("full accepted-pool selection and preparation required")
    lengths = {}
    for row in read_jsonl(source):
        if row["id"] in lengths or row["family_id"] in excluded or not row["type"].startswith("GSM_"):
            raise ValueError("invalid training candidate")
        lengths[row["id"]] = (len(row["input_ids"]), row["supervised_tokens"])
    if lengths.keys() != set(draft["candidate_example_ids"]):
        raise ValueError("training pool differs from candidate pool")
    total_tokens = sum(tokens for tokens, _ in lengths.values())
    if total_tokens != prep["candidate_input_tokens"]:
        raise ValueError("candidate token total differs from preparation")
    # Use the tokens in 2,500 average-length pool examples as the common budget for all selectors.
    budget = (2500 * total_tokens + len(lengths) // 2) // len(lengths)
    rds_ids = [row["id"] for row in rds_selection["ordered_candidates"]]
    if len(rds_ids) != len(lengths) or set(rds_ids) != lengths.keys():
        raise ValueError("full RDS+ order is not a permutation of the accepted pool")
    rds_prefix = [item.id for item in nearest_prefix(
        [Example(identifier, lengths[identifier][0]) for identifier in rds_ids], budget)]
    if rds_prefix != [row["id"] for row in rds_selection["selected"]] or rds_selection["target_tokens"] != budget:
        raise ValueError("RDS+ prefix differs from the smaller-budget rule")

    evaluation = read(EVALUATION)
    pilot = read(PILOT_CONFIG)
    if evaluation["pins"] != pilot["pins"] or max(length for length, _ in lengths.values()) > pilot["token_policy"]["max_length"]:
        raise ValueError("evaluation pins or training length limit differ from the validated configuration")
    # Count candidate preparation as shared work and charge query preparation to RDS+.
    shared = prep["wall_seconds"] - prep["query_preprocessing_seconds"]
    rds_seconds = rds_terminal["wall_seconds"] + prep["query_preprocessing_seconds"]
    runs = {}
    for pair in TRAINING_SEEDS:
        start = perf_counter()
        prefix = nearest_prefix(random_order([Example(identifier, counts[0]) for identifier, counts in lengths.items()],
                                             RANDOM_SEEDS[pair]), budget)
        runs[f"random-{pair}"] = run_manifest("random", pair, [row.id for row in prefix], lengths, budget,
                                             perf_counter() - start, shared)
        runs[f"rds-plus-{pair}"] = run_manifest("rds-plus", pair, rds_prefix, lengths, budget, rds_seconds, shared)
    development = development_rows(draft)
    config = {
        "schema_version": "itm390-primary-training-v1", "status": "frozen_before_primary_outcomes",
        "scope": "four run primary comparison",
        "pins": pilot["pins"], "peft": pilot["peft"], "token_policy": pilot["token_policy"],
        "epochs": 1, "budget_input_tokens": budget,
        "budget_rule": "2,500 × accepted pool mean serialized input tokens, rounded to nearest integer; nearest complete-record prefix, shorter on ties",
        "training_order": "Sort selected IDs then shuffle using the paired training seed; one exposure per record",
        "training_seeds": TRAINING_SEEDS, "random_selection_seeds": RANDOM_SEEDS,
        "optimizer_details": {"weight_decay": 0.01, "betas": [0.9, 0.999], "epsilon": 1e-8,
                              "initial_grad_scale": 1024, "gradient_clip_norm": 1.0},
        "vram_headroom_bytes": pilot["resource_limits"]["vram_headroom_bytes"], "thermal_stop_c": 87,
        "device": rds_terminal["device"],
        "environment_sha256": fingerprint(environment()),   
        "assignment_sha256": fingerprint(assignment), "proposal_sha256": fingerprint(draft),
        "prepared_sha256": fingerprint(prep), "candidate_file_sha256": prep["candidate_file_sha256"],
        "rds_selection_sha256": fingerprint(rds_selection),
        "evaluation_file": EVALUATION.relative_to(ROOT).as_posix(), "evaluation_sha256": fingerprint(evaluation),
        "development_family_ids": draft["development"], "development_sha256": fingerprint(development),
        "development_order": "development manifest order", "gsm8k_test_access_authorized": False,
        "runs": {name: fingerprint(manifest) for name, manifest in runs.items()},
    }
    output.mkdir()
    for name, manifest in runs.items():
        write_new(output / f"{name}.json", manifest)
    write_new(output / "development.json", development)
    write_new(output / "config.json", config)
    return config, runs


# Reconstruct a run's inputs from its saved plan and verify both IDs and token totals.
def load_run(prepared, plan, name):
    config = read(plan / "config.json")
    manifest = read(plan / f"{name}.json")
    evaluation = read(EVALUATION)
    development = read(plan / "development.json")
    _, draft, assignment, excluded = accepted_inputs()
    if (config["status"] != "frozen_before_primary_outcomes"
            or config["gsm8k_test_access_authorized"] is not False
            or fingerprint(manifest) != config["runs"][name]
            or fingerprint(evaluation) != config["evaluation_sha256"]
            or fingerprint(development) != config["development_sha256"]
            or fingerprint(assignment) != config["assignment_sha256"]
            or fingerprint(draft) != config["proposal_sha256"]
            or fingerprint(environment()) != config["environment_sha256"]):
        raise ValueError("run differs from the frozen primary configuration")
    families = [row["family_id"] for row in development]
    if families != draft["development"] or families != config["development_family_ids"]:
        raise ValueError("development questions differ from accepted order")
    selected = manifest["training_order_ids"]
    wanted = set(selected)
    if (len(wanted) != len(selected) or wanted != set(manifest["selected_ids"])
            or not wanted <= set(draft["candidate_example_ids"])):
        raise ValueError("run subset differs from the accepted candidates")
    source = prepared / "candidates.jsonl"
    if file_sha256(source) != config["candidate_file_sha256"]:
        raise ValueError("prepared candidate file differs from freeze")
    encoded = {}
    for row in read_jsonl(source):
        identifier = row["id"]
        if identifier in wanted:
            ids, supervised = row["input_ids"], row["supervised_tokens"]
            if (identifier in encoded or row["family_id"] in excluded or not row["type"].startswith("GSM_")
                    or not 0 < supervised < len(ids) <= config["token_policy"]["max_length"]):
                raise ValueError("invalid frozen training record")
            # Rebuild labels from the saved response length so prompt positions are ignored by the loss.
            encoded[identifier] = {"id": identifier, "input_ids": ids, "attention_mask": [1] * len(ids),
                                   "labels": [-100] * (len(ids) - supervised) + ids[-supervised:]}
    inputs = [encoded[identifier] for identifier in selected]
    if (sum(len(row["input_ids"]) for row in inputs) != manifest["input_tokens"]
            or sum(sum(label != -100 for label in row["labels"]) for row in inputs) != manifest["supervised_tokens"]):
        raise ValueError("run token totals differ from freeze")
    return config, manifest, evaluation, inputs, development


# Read the first GPU's reported temperature in degrees Celsius.
def gpu_temperature():
    result = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu",
                                      "--format=csv,noheader,nounits"], text=True, timeout=10)
    return float(result.splitlines()[0])


# Train one adapter on the selected examples and evaluate its saved checkpoint on development.
def train_and_evaluate(output, config, manifest, evaluation, inputs, development, deadline):
    started = perf_counter()
    import torch
    import psutil
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM

    free, total = torch.cuda.mem_get_info()
    if torch.cuda.get_device_name() != config["device"]:
        raise RuntimeError("training hardware differs from the measured selection host")
    torch.cuda.set_per_process_memory_fraction((free - config["vram_headroom_bytes"]) / total)
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(2)
    torch.manual_seed(manifest["training_seed"])
    options = dict(local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16, device_map={"": 0})
    peft = config["peft"]
    model = AutoModelForCausalLM.from_pretrained(MODEL, **options)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=peft["rank"], lora_alpha=peft["alpha"],
                           lora_dropout=peft["dropout"], target_modules=peft["target_modules"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Only trainable parameters go to the optimizer. The pretrained base stays frozen.
    parameters = [value for value in model.parameters() if value.requires_grad]
    if not parameters or any(value.dtype != torch.float32 for value in parameters):
        raise RuntimeError("expected FP32 trainable adapter parameters")
    opt = config["optimizer_details"]
    optimizer = torch.optim.AdamW(parameters, lr=peft["learning_rate"], weight_decay=opt["weight_decay"],
                                 betas=tuple(opt["betas"]), eps=opt["epsilon"], foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=opt["initial_grad_scale"])
    model.train()
    process = psutil.Process()
    counts = Counter()
    loss_sum = 0.0
    accumulation = peft["gradient_accumulation"]
    temperature = gpu_temperature()
    step = 0
    train_start = perf_counter()
    with (output / "training.jsonl").open("x", encoding="utf-8") as log:
        for step, offset in enumerate(range(0, len(inputs), accumulation), 1):
            if step % 20 == 1:
                temperature = gpu_temperature()
                if temperature >= config["thermal_stop_c"]:
                    raise RuntimeError(f"GPU reached the thermal stop threshold: {temperature}")
            step_start = perf_counter()
            batches = [collate_right([row], config["token_policy"]) for row in inputs[offset:offset + accumulation]]
            exposure = exposure_counts(batches)
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for batch in batches:
                if perf_counter() >= deadline:
                    raise TimeoutError("primary run time limit reached in training")
                tensors = {key: torch.tensor(value, device="cuda") for key, value in batch.items()}
                targets = exposure_counts([batch])["supervised_target_tokens"]
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(**tensors).loss
                observed = loss.item()
                if not math.isfinite(observed):
                    raise FloatingPointError("nonfinite loss")
                # Weight each microbatch by its share of supervised tokens so each target token counts equally in the update.
                scaler.scale(loss * (targets / exposure["supervised_target_tokens"])).backward()
                step_loss += observed * targets
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, opt["gradient_clip_norm"], error_if_nonfinite=True).item()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            loss_sum += step_loss
            counts.update(exposure)
            log_record(log, {"step": step, "loss": step_loss / exposure["supervised_target_tokens"],
                             "gradient_norm": norm, "seconds": perf_counter() - step_start, **exposure,
                             "cuda_allocated_peak_bytes": torch.cuda.max_memory_allocated(),
                             "cuda_reserved_peak_bytes": torch.cuda.max_memory_reserved(),
                             "host_rss_bytes": process.memory_info().rss, "gpu_temp_c": temperature})
    # Compare observed token exposure with the plan before accepting training metrics.
    if (counts["forward_nonpadding_tokens"] != manifest["input_tokens"]
            or counts["supervised_target_tokens"] != manifest["supervised_tokens"]):
        raise RuntimeError("observed token exposures differ from the frozen run")
    metrics = {
        **counts, "steps": step, "training_seconds": perf_counter() - train_start,
        "training_loss": loss_sum / counts["supervised_target_tokens"],
        "training_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "training_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "trainable_parameters": sum(value.numel() for value in parameters),
    }
    checkpoint = output / "adapter"
    model.save_pretrained(checkpoint, safe_serialization=True)
    metrics["training_with_setup_and_save_seconds"] = perf_counter() - started
    write_new(output / "training-metrics.json", metrics)
    tokenizer = PilotTokenizer()
    # Compare the first batch's generated tokens before and after loading the saved adapter.
    first = development[:evaluation["batch_size"]]
    before, _ = next(evaluate_frozen(model, tokenizer, first, evaluation, deadline))
    del optimizer, parameters, model
    torch.cuda.empty_cache()
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, **options), checkpoint)
    correct = total_questions = parsed = 0
    evaluation_start = perf_counter()
    with (output / "development-predictions.jsonl").open("x", encoding="utf-8") as predictions, \
         (output / "development-benchmark.jsonl").open("x", encoding="utf-8") as timings:
        for rows, timing in evaluate_frozen(model, tokenizer, development, evaluation, deadline):
            if total_questions == 0:
                old_ids = [row["generated_token_ids"] for row in before]
                new_ids = [row["generated_token_ids"] for row in rows]
                inventory = adapter_inventory(checkpoint)
                write_new(output / "adapter-reload.json", {**inventory, "reload_verified": old_ids == new_ids,
                          "probe_family_ids": [row["family_id"] for row in first],
                          "before_token_ids": old_ids, "after_token_ids": new_ids})
                if old_ids != new_ids:
                    raise RuntimeError("reloaded adapter changed the frozen first batch")
            if gpu_temperature() >= config["thermal_stop_c"]:
                raise RuntimeError("GPU reached the thermal stop threshold during evaluation")
            log_record(timings, timing)
            for row in rows:
                log_record(predictions, row)
            correct += sum(row["correct"] for row in rows)
            parsed += sum(row["prediction"] is not None for row in rows)
            total_questions += len(rows)
    return {**metrics, "development_correct": correct, "development_total": total_questions,
            "development_accuracy": correct / total_questions, "development_parsed": parsed,
            "evaluation_seconds": perf_counter() - evaluation_start,
            "standalone_selection_seconds": manifest["standalone_selection_seconds"],
            "standalone_selection_plus_training_seconds":
                manifest["standalone_selection_seconds"] + metrics["training_with_setup_and_save_seconds"],
            "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved()}


# Freeze a comparison, check one plan, or train it under a wall-time limit.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    freeze_cmd = sub.add_parser("freeze")
    freeze_cmd.add_argument("prepared", type=artifact_dir)
    freeze_cmd.add_argument("rds", type=artifact_dir)
    freeze_cmd.add_argument("plan", type=artifact_dir)
    for action in ("check", "train"):
        command = sub.add_parser(action)
        command.add_argument("prepared", type=artifact_dir)
        command.add_argument("plan", type=artifact_dir)
        command.add_argument("name", choices=("random-a", "random-b", "rds-plus-a", "rds-plus-b"))
        if action == "train":
            command.add_argument("--wall-seconds", type=int, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        config, runs = freeze(args.prepared, args.rds, args.plan)
        print(config["budget_input_tokens"], {name: row["input_tokens"] for name, row in runs.items()}, flush=True)
        return
    preparation_started = perf_counter()
    config, manifest, evaluation, inputs, development = load_run(args.prepared, args.plan, args.name)
    if args.action == "check":
        print(f"Verified {args.name}: {len(inputs)} examples, {manifest['input_tokens']} input tokens, "
              f"{len(development)} reserved development questions", flush=True)
        return
    if args.wall_seconds <= 0:
        parser.error("wall limit must be positive")
    verify_local_files(MODEL, config["pins"])
    preparation_seconds = perf_counter() - preparation_started
    output = args.plan / args.name
    output.mkdir()
    started = perf_counter()
    write_new(output / "started.json", {"status": "started", "run_sha256": fingerprint(manifest),
              "config_sha256": fingerprint(config), "wall_limit_seconds": args.wall_seconds})
    try:
        result = train_and_evaluate(output, config, manifest, evaluation, inputs, development, started + args.wall_seconds)
    except BaseException as error:
        write_new(output / "terminal.json", {"status": "failed", "error": repr(error),
                  "traceback": traceback.format_exc(), "wall_seconds": perf_counter() - started})
        raise
    write_new(output / "terminal.json", {"status": "succeeded", "wall_seconds": perf_counter() - started,
              "run_preparation_seconds": preparation_seconds, **result})


if __name__ == "__main__":
    main()
