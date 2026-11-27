# Add five training runs to the four-run comparison to cover three methods and three seeds.
"""Extend the frozen four-run study by reusing its trainer and input validation."""

import argparse
from copy import deepcopy
from time import perf_counter
import traceback

from .audit import fingerprint
from .pilot import verify_local_files
from .primary import EVALUATION, load_run, train_and_evaluate
from .random_pilot import MODEL, environment, read
from .rds_plus import artifact_dir, read_jsonl
from .readiness import ROOT, write_new
from .selection import Example, nearest_prefix, random_order
from .sources import file_sha256


OLD = ROOT / "artifacts/primary-comparison-01"
PREPARED = ROOT / "artifacts/rds-plus-prepared-01"
NEW_NAMES = ("minilm-a", "minilm-b", "minilm-c", "random-c", "rds-plus-c")


# Build the five new manifests from the original budget, pool and evaluation settings.
def freeze(plan, selector):
    decisions = read(plan / "decisions.json")
    old = read(OLD / "config.json")
    selection = read(selector / "selection.json")
    receipt = read(selector / "terminal.json")
    if receipt["status"] != "succeeded" or not receipt["deterministic_order_reproduced"]:
        raise ValueError("MiniLM selector must finish and validate before training")
    if fingerprint(environment()) != old["environment_sha256"]:
        raise ValueError("original Qwen training environment changed")
    if fingerprint(read(EVALUATION)) != old["evaluation_sha256"]:
        raise ValueError("frozen evaluation protocol changed")
    if read(selector / "started.json")["decisions_sha256"] != fingerprint(decisions):
        raise ValueError("selector choices differ from pre-outcome record")
    if file_sha256(PREPARED / "candidates.jsonl") != old["candidate_file_sha256"]:
        raise ValueError("candidate file differs from original freeze")
    lengths = {row["id"]: (len(row["input_ids"]), row["supervised_tokens"])
               for row in read_jsonl(PREPARED / "candidates.jsonl")}
    old_rds = read(OLD / "rds-plus-a.json")
    runs = {}
    for name in NEW_NAMES:
        method, pair = name.rsplit("-", 1)
        seed = decisions["training_seeds"][pair]
        if method == "random":
            start = perf_counter()
            order = random_order([Example(identifier, count[0]) for identifier, count in lengths.items()],
                                 decisions["random_selection_seed_c"])
            selected = [item.id for item in nearest_prefix(order, old["budget_input_tokens"])]
            method_seconds = perf_counter() - start
        elif method == "rds-plus":
            selected = old_rds["selected_ids"]
            method_seconds = old_rds["method_selection_seconds"]
        else:
            selected = selection["selected_ids"]
            method_seconds = receipt["wall_seconds"]
        # Shuffle the chosen IDs for training only after each selector has fixed its membership.
        ordered = random_order([Example(identifier, lengths[identifier][0]) for identifier in selected], seed)
        manifest = {
            "method": method, "pair": pair, "training_seed": seed,
            "selection_seed": decisions["random_selection_seed_c"] if method == "random" else None,
            "selected_ids": selected, "training_order_ids": [row.id for row in ordered],
            "training_examples": len(selected), "target_input_tokens": old["budget_input_tokens"],
            "input_tokens": sum(lengths[identifier][0] for identifier in selected),
            "input_token_delta": sum(lengths[identifier][0] for identifier in selected) - old["budget_input_tokens"],
            "supervised_tokens": sum(lengths[identifier][1] for identifier in selected),
            "max_selected_length": max(lengths[identifier][0] for identifier in selected),
            "method_selection_seconds": method_seconds,
            "shared_preprocessing_seconds": old_rds["shared_preprocessing_seconds"],
            "standalone_selection_seconds": method_seconds + old_rds["shared_preprocessing_seconds"],
        }
        runs[name] = manifest
    # Keep the added runs comparable with the original four.
    config = deepcopy(old)
    config.update(
        scope=decisions["scope"],
        training_seeds=decisions["training_seeds"],
        random_selection_seeds={**old["random_selection_seeds"], "c": decisions["random_selection_seed_c"]},
        runs={name: fingerprint(manifest) for name, manifest in runs.items()},
        original_four_run_config_sha256=fingerprint(old),
        existing_runs={name: {"directory": (OLD / name).relative_to(ROOT).as_posix(), "manifest_sha256": digest}
                       for name, digest in old["runs"].items()},
        extension_decisions_sha256=fingerprint(decisions),
        minilm_selection_sha256=fingerprint(selection),
        freeze_scope="Five new outcomes only; earlier four outcomes already observed and preserved",
    )
    for name, manifest in runs.items():
        write_new(plan / f"{name}.json", manifest)
    write_new(plan / "development.json", read(OLD / "development.json"))
    write_new(plan / "config.json", config)
    for name in NEW_NAMES:
        _, manifest, _, inputs, dev = load_run(PREPARED, plan, name)
        print(name, len(inputs), manifest["input_tokens"], manifest["training_seed"], len(dev), flush=True)


# Validate one extension run and record its training and development results.
def execute(plan, name, seconds):
    prep_started = perf_counter()
    config, manifest, evaluation, inputs, development = load_run(PREPARED, plan, name)
    verify_local_files(MODEL, config["pins"])
    prep_seconds = perf_counter() - prep_started
    output = plan / name
    output.mkdir()
    started = perf_counter()
    write_new(output / "started.json", {"status": "started", "config_sha256": fingerprint(config),
              "run_sha256": fingerprint(manifest), "wall_limit_seconds": seconds})
    try:
        result = train_and_evaluate(output, config, manifest, evaluation, inputs, development, started + seconds)
    except BaseException as error:
        write_new(output / "terminal.json", {"status": "failed", "error": repr(error),
                  "traceback": traceback.format_exc(), "wall_seconds": perf_counter() - started})
        raise
    write_new(output / "terminal.json", {"status": "succeeded", "run_preparation_seconds": prep_seconds,
              "wall_seconds": perf_counter() - started, **result})
    print(name, result["development_correct"], "/", result["development_total"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    command = sub.add_parser("freeze")
    command.add_argument("plan", type=artifact_dir)
    command.add_argument("selector", type=artifact_dir)
    command = sub.add_parser("train")
    command.add_argument("plan", type=artifact_dir)
    command.add_argument("name", choices=NEW_NAMES)
    command.add_argument("--wall-seconds", type=int, default=5400)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.plan, args.selector)
    elif args.wall_seconds <= 0:
        parser.error("wall seconds must be positive")
    else:
        execute(args.plan, args.name, args.wall_seconds)
