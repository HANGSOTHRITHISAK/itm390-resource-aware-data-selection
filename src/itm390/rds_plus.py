# Rank training candidates by similarity to reserved GSM8K query examples.
"""Prepare the accepted RDS+ pool and measure exact target-directed selection."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter
import traceback

from .audit import family_id, fingerprint
from .pilot import encode_row, verify_local_files
from .random_pilot import MODEL, PilotTokenizer, experiment_sources, log_record, read, source_path
from .readiness import ROOT, write_new
from .selection import Example, nearest_prefix, random_order
from .sources import file_sha256


PILOT_CONFIG = ROOT / "artifacts/random-peft-pilot-01/config.json"
# Length buckets group similar sequences to reduce padding during extraction.
LENGTH_LIMITS = (128, 256, 384, 512, 768, 1024, 1536, 2048)
SAMPLE_SEED = 39020
EXTRACTION_BATCH_SIZE = 16
PADDED_TOKEN_LIMIT = 8192


# Return the reviewed pool and excluded families after checking their saved fingerprints.
def accepted_inputs():
    policy, draft, assignment = experiment_sources()
    review = read(ROOT / "docs/m3b-assignment-review.json")
    inventory = read(ROOT / "artifacts/m3b-assignment-review-v1/assignments.json")
    if (review["proposal_sha256"] != fingerprint(draft)
            or review["assignment_review_sha256"] != fingerprint(inventory)
            or review["excluded_family_ids_sha256"] != fingerprint(inventory["excluded_family_ids"])):
        raise ValueError("assignment evidence binding mismatch")
    return policy, draft, assignment, set(inventory["excluded_family_ids"])


# Return the training family for an eligible, previously unseen GSM candidate.
def validate_candidate(row, identifier, seen, excluded):
    family = family_id("gsm8k-train", row["original_question"])
    if identifier in seen or family in excluded or not row["type"].startswith("GSM_"):
        raise ValueError(f"ineligible or duplicate accepted candidate: {identifier}")
    return family


# Encode the candidate pool and reserved question-answer examples for representation extraction.
def prepare(output):
    started = perf_counter()
    _, draft, assignment, excluded = accepted_inputs()
    from ijson import items
    import pyarrow.parquet as pq

    config = read(PILOT_CONFIG)
    tokenizer = PilotTokenizer()
    token_policy = {**config["token_policy"], "max_length": read(MODEL / "config.json")["max_position_embeddings"]}
    if (tokenizer.eos, tokenizer.pad) != (token_policy["eos_token_id"], token_policy["pad_token_id"]):
        raise ValueError("unexpected tokenizer special tokens")
    lock = read(ROOT / "docs/dataset-sources.json")
    raw_path, raw_hash = source_path(lock, "metamath")
    gsm_path, gsm_hash = source_path(lock, "gsm8k")
    verification_seconds = perf_counter() - started
    ids = draft["candidate_example_ids"]
    wanted = set(ids)
    if len(wanted) != len(ids) or any(not identifier.endswith(":1") for identifier in ids):
        raise ValueError("accepted pool contains duplicate IDs or identical occurrences")
    output.mkdir()
    lengths = Counter()
    variants = Counter()
    seen = set()
    total_tokens = supervised_tokens = 0
    candidate_tokenization = 0.0
    with raw_path.open("rb") as stream, (output / "candidates.jsonl").open("x", encoding="utf-8") as out:
        for row in items(stream, "item", use_float=True):
            identifier = f"metamath:{fingerprint(row)}:1"
            if identifier not in wanted:
                continue
            family = validate_candidate(row, identifier, seen, excluded)
            encode_start = perf_counter()
            encoded = encode_row({**row, "id": identifier}, tokenizer, token_policy)
            candidate_tokenization += perf_counter() - encode_start
            ids_row = encoded["input_ids"]
            length = len(ids_row)
            # Count labels after the one-token shift used by causal language model training.
            targets = sum(label != -100 for label in encoded["labels"][1:])
            lengths[length] += 1
            variants[row["type"]] += 1
            total_tokens += length
            supervised_tokens += targets
            seen.add(identifier)
            log_record(out, {"id": identifier, "family_id": family, "type": row["type"],
                             "input_ids": ids_row, "supervised_tokens": targets})
    if seen != wanted:
        raise ValueError("candidate pool did not fully resolve in pinned MetaMathQA")
    candidates_seconds = perf_counter() - started - verification_seconds
    query_started = perf_counter()
    queries = {}
    wanted_queries = set(draft["query"])
    for row in pq.read_table(gsm_path, columns=["question", "answer"], use_threads=False).to_pylist():
        family = family_id("gsm8k-train", row["question"])
        if family in wanted_queries:
            if family in queries or "####" not in row["answer"]:
                raise ValueError(f"invalid labeled query family: {family}")
            encoded = encode_row({"id": family, "query": row["question"], "response": row["answer"]},
                                 tokenizer, token_policy)
            queries[family] = {"id": family, "input_ids": encoded["input_ids"]}
    if queries.keys() != wanted_queries:
        raise ValueError("query set did not resolve in pinned GSM8K train")
    write_new(output / "queries.json", [queries[family] for family in draft["query"]])
    write_new(output / "prepared.json", {
        "status": "succeeded", "assignment_sha256": fingerprint(assignment), "proposal_sha256": fingerprint(draft),
        "source_sha256": {"metamath_train": raw_hash, "gsm8k_train": gsm_hash},
        "candidate_file_sha256": file_sha256(output / "candidates.jsonl"),
        "query_file_sha256": file_sha256(output / "queries.json"),
        "candidate_count": len(ids), "query_count": len(queries), "variant_counts": variants,
        "length_counts": lengths, "candidate_input_tokens": total_tokens,
        "candidate_supervised_tokens": supervised_tokens,
        "mean_candidate_input_tokens": total_tokens / len(ids), "maximum_candidate_tokens": max(lengths),
        "over_pilot_cap": sum(count for length, count in lengths.items() if length > config["token_policy"]["max_length"]),
        "query_input_tokens": sum(len(query["input_ids"]) for query in queries.values()),
        "token_policy": token_policy, "verification_and_setup_seconds": verification_seconds,
        "candidate_preprocessing_seconds": candidates_seconds, "candidate_tokenization_seconds": candidate_tokenization,
        "query_preprocessing_seconds": perf_counter() - query_started, "wall_seconds": perf_counter() - started,
    })
    print(f"Prepared {len(ids):,} candidates and {len(queries)} labeled queries, "
          f"{total_tokens:,} candidate tokens; longest {max(lengths)}", flush=True)


# Stream prepared rows so callers can filter them without loading the whole file.
def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


# Assign the smallest length limit that fits, with a separate bucket for longer rows.
def bucket(length):
    return next((limit for limit in LENGTH_LIMITS if length <= limit), LENGTH_LIMITS[-1] + 1)


# Group IDs by length and optionally take a seeded sample from each bucket.
def bucket_ids(prepared, full):
    groups = {}
    for row in read_jsonl(prepared / "candidates.jsonl"):
        length = len(row["input_ids"])
        groups.setdefault(bucket(length), []).append(Example(row["id"], length))
    return {limit: (examples if full else random_order(examples, SAMPLE_SEED)
                    [:max(32, math.ceil(len(examples) * 0.03))])
            for limit, examples in sorted(groups.items())}


# Limit batch size and padded tokens. A row over the token limit gets a batch of its own.
def batch_ranges(rows):
    end = 0
    while end < len(rows):
        start = end
        while end < len(rows) and end - start < EXTRACTION_BATCH_SIZE:
            width = len(rows[end]["input_ids"])
            if end > start and width * (end - start + 1) > PADDED_TOKEN_LIMIT:
                break
            end += 1
        yield rows[start:end]


# Reduce each sequence of token vectors to one position-weighted vector.
def weighted_pool(hidden, mask):
    import torch

    # Give later tokens more weight in the pooled representation. Padding contributes zero weight.
    weights = mask.cumsum(-1).to(torch.float32) * mask
    return (hidden.float() * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True)


# Right-pad a length-sorted batch and return one pooled CPU vector per row.
def encode_group(model, rows, pad_id):
    import torch

    width = len(rows[-1]["input_ids"])
    lengths = [len(row["input_ids"]) for row in rows]
    mask = torch.arange(width, device="cuda")[None, :] < torch.tensor(lengths, device="cuda")[:, None]
    ids = torch.tensor([row["input_ids"] + [pad_id] * (width - length)
                        for row, length in zip(rows, lengths, strict=True)], device="cuda")
    with torch.inference_mode():
        hidden = model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
        vectors = weighted_pool(hidden, mask)
    return vectors.cpu().numpy()


# Extract representations in length order and return the matching IDs with the matrix.
def extract(model, rows, pad_id, label, log, deadline, process, thermal):
    import numpy as np
    import torch

    rows = sorted(rows, key=lambda row: (len(row["input_ids"]), row["id"]))
    pieces = []
    for group in batch_ranges(rows):
        if perf_counter() >= deadline:
            raise TimeoutError("selector time limit reached")
        if len(pieces) % 20 == 0:
            thermal()
        start = perf_counter()
        vectors = encode_group(model, group, pad_id)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        pieces.append(vectors)
        count = sum(len(row["input_ids"]) for row in group)
        padded = len(group) * len(group[-1]["input_ids"])
        log_record(log, {"stage": label, "rows": len(group), "tokens": count, "padded_tokens": padded,
                         "min_length": len(group[0]["input_ids"]), "max_length": len(group[-1]["input_ids"]),
                         "seconds": seconds, "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                         "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                         "host_rss_bytes": process.memory_info().rss})
    return [row["id"] for row in rows], np.concatenate(pieces)


# Return candidate IDs, cosine similarities and a ranking for each query.
def cosine_rank(query_ids, query_vectors, candidate_ids, candidate_vectors):
    import numpy as np

    if len(set(query_ids)) != len(query_ids) or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("duplicate query or candidate ID")
    if len(query_ids) != len(query_vectors) or len(candidate_ids) != len(candidate_vectors):
        raise ValueError("vectors do not align with IDs")
    candidate_order = sorted(range(len(candidate_ids)), key=candidate_ids.__getitem__)
    candidates = [candidate_ids[index] for index in candidate_order]
    matrix = np.ascontiguousarray(candidate_vectors[candidate_order], dtype=np.float32)
    queries = np.ascontiguousarray(query_vectors, dtype=np.float32)
    matrix_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    query_norms = np.linalg.norm(queries, axis=1, keepdims=True)
    if (not np.isfinite(matrix_norms).all() or not np.isfinite(query_norms).all()
            or (matrix_norms == 0).any() or (query_norms == 0).any()):
        raise ValueError("invalid representation")
    # Unit-length vectors turn the dot product into cosine similarity. Stable sorting breaks ties by ID.
    scores = (queries / query_norms) @ (matrix / matrix_norms).T
    rankings = np.argsort(-scores, axis=1, kind="stable")
    return candidates, scores, rankings


# Take the best unused candidate for each query in turn until the pool is exhausted.
def round_robin(query_ids, candidate_ids, scores, rankings):
    used = set()
    iterators = [iter(ranking) for ranking in rankings]
    while len(used) < len(candidate_ids):
        for index, (query, ranking) in enumerate(zip(query_ids, iterators, strict=True)):
            candidate = next((item for item in ranking if item not in used), None)
            if candidate is not None:
                used.add(candidate)
                yield {"id": candidate_ids[candidate], "query_family_id": query,
                       "cosine": float(scores[index, candidate])}


# Run extraction and ranking on the full pool or the length-stratified sample.
def run(prepared, output, full, wall_seconds):
    started = perf_counter()
    deadline = started + wall_seconds
    _, draft, assignment, excluded = accepted_inputs()
    config = read(PILOT_CONFIG)
    prep = read(prepared / "prepared.json")
    if (prep["assignment_sha256"] != fingerprint(assignment) or prep["proposal_sha256"] != fingerprint(draft)
            or prep["candidate_file_sha256"] != file_sha256(prepared / "candidates.jsonl")
            or prep["query_file_sha256"] != file_sha256(prepared / "queries.json")):
        raise ValueError("prepared pool does not match acceptance or source hashes")
    output.mkdir()
    write_new(output / "started.json", {"status": "started", "full_pool": full, "wall_limit_seconds": wall_seconds,
              "prepared_sha256": fingerprint(prep), "sample_seed": None if full else SAMPLE_SEED,
              "representation": "FP16 Qwen final hidden states, position-weighted mean in FP32",
              "similarity": "FP32 cosine", "query_order": "query manifest order",
              "tie_break": "ascending candidate ID", "batch_size_limit": EXTRACTION_BATCH_SIZE,
              "padded_token_limit": PADDED_TOKEN_LIMIT, "pins": config["pins"]})
    try:
        import numpy as np
        import psutil
        import subprocess
        import torch
        from transformers import AutoModelForCausalLM

        process = psutil.Process()
        groups = bucket_ids(prepared, full)
        wanted = {example.id for examples in groups.values() for example in examples}
        query_rows = read(prepared / "queries.json")
        if [row["id"] for row in query_rows] != draft["query"]:
            raise ValueError("labeled query order differs from acceptance")
        buckets = {limit: [] for limit in groups}
        seen = set()
        for row in read_jsonl(prepared / "candidates.jsonl"):
            if row["id"] in wanted:
                if row["id"] in seen or row["family_id"] in excluded or not row["type"].startswith("GSM_"):
                    raise ValueError("prepared candidate violates accepted exclusions")
                buckets[bucket(len(row["input_ids"]))].append(row)
                seen.add(row["id"])
        if seen != wanted or not wanted <= set(draft["candidate_example_ids"]):
            raise ValueError("candidate selection differs from accepted pool")
        verify_local_files(MODEL, config["pins"])
        torch.set_num_threads(2)
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(
            (free - config["resource_limits"]["vram_headroom_bytes"]) / total)
        temperatures = []

        def thermal():
            observed = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu",
                                                 "--format=csv,noheader,nounits"], text=True, timeout=10)
            temperature = float(observed.splitlines()[0])
            temperatures.append(temperature)
            if temperature >= 87:
                raise RuntimeError(f"GPU reached the 87 C stop threshold: {temperature}")

        thermal()
        setup_seconds = perf_counter() - started
        load_started = perf_counter()
        causal_model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16, device_map={"": 0},
        ).eval()
        model = causal_model.model
        torch.cuda.synchronize()
        model_load_seconds = perf_counter() - load_started
        pad_id = config["token_policy"]["pad_token_id"]
        extraction_started = perf_counter()
        candidate_ids, representations = [], []
        with (output / "extraction.jsonl").open("x", encoding="utf-8") as log:
            query_ids, queries = extract(model, query_rows, pad_id, "queries", log, deadline, process, thermal)
            shortest = min((row for rows in buckets.values() for row in rows),
                           key=lambda row: (len(row["input_ids"]), row["id"]))
            max_len_row = max((row for rows in buckets.values() for row in rows), key=lambda row: len(row["input_ids"]))
            probe = encode_group(model, [shortest], pad_id)[0]
            padded_probe = encode_group(model, [shortest, max_len_row], pad_id)[0]
            for limit, rows in buckets.items():
                ids, vectors = extract(model, rows, pad_id, str(limit), log, deadline, process, thermal)
                candidate_ids.extend(ids)
                representations.append(vectors)
                print(f"Extracted {len(ids)} candidates in length bucket {limit}", flush=True)
        thermal()
        extraction_wall = perf_counter() - extraction_started
        # Restore the reserved query order after length sorting so each query gets its intended turn.
        query_lookup = {identifier: vector for identifier, vector in zip(query_ids, queries, strict=True)}
        query_ids = draft["query"]
        queries = np.stack([query_lookup[identifier] for identifier in query_ids])
        candidates = np.concatenate(representations)
        # Compare a short example encoded alone and with padding to check the effect on its vector.
        padding_cosine = float(np.dot(probe, padded_probe) /
                               (np.linalg.norm(probe) * np.linalg.norm(padded_probe)))
        if padding_cosine < 0.999 or candidates.shape[1] != model.config.hidden_size:
            raise ValueError("representation padding or dimension check failed")
        rank_started = perf_counter()
        names, scores, rankings = cosine_rank(query_ids, queries, candidate_ids, candidates)
        cosine_and_sort_seconds = perf_counter() - rank_started
        rr_started = perf_counter()
        ordered = list(round_robin(query_ids, names, scores, rankings))
        round_robin_seconds = perf_counter() - rr_started
        if {row["id"] for row in ordered} != wanted or len(ordered) != len(wanted):
            raise ValueError("RDS+ did not produce an exact permutation")
        if [row["query_family_id"] for row in ordered[:len(query_ids)]] != query_ids:
            raise ValueError("RDS+ query cycle differs from accepted order")
        if not full:
            repeat_names, repeat_scores, repeat_ranks = cosine_rank(query_ids, queries, candidate_ids, candidates)
            if list(round_robin(query_ids, repeat_names, repeat_scores, repeat_ranks)) != ordered:
                raise ValueError("RDS+ ranking did not reproduce")
        lengths = {row["id"]: (len(row["input_ids"]), row["supervised_tokens"])
                   for rows in buckets.values() for row in rows}
        # The full budget is the token cost of 2,500 average pool examples. The sample uses 5% of its tokens.
        primary_budget = (2500 * prep["candidate_input_tokens"] + prep["candidate_count"] // 2) // prep["candidate_count"]
        budget = primary_budget if full else round(0.05 * sum(length for length, _ in lengths.values()))
        prefix = nearest_prefix([Example(row["id"], lengths[row["id"]][0]) for row in ordered], budget)
        if not prefix:
            raise ValueError("empty RDS+ budget prefix")
        selected = {row.id for row in prefix}
        export_started = perf_counter()
        np.save(output / "candidate-representations.npy", candidates, allow_pickle=False)
        np.save(output / "query-representations.npy", queries, allow_pickle=False)
        write_new(output / "representation-ids.json", {"candidate_ids": candidate_ids, "query_ids": query_ids})
        write_new(output / "selection.json", {
            "full_pool": full, "budget_kind": "primary" if full else "feasibility_only",
            "target_tokens": budget, "selected": [row for row in ordered if row["id"] in selected],
            "ordered_candidates": ordered if full else [row["id"] for row in ordered],
            "input_tokens": sum(lengths[identifier][0] for identifier in selected),
            "supervised_tokens": sum(lengths[identifier][1] for identifier in selected),
        })
        metrics = {"status": "succeeded", "full_pool": full, "candidate_count": len(candidate_ids),
                   "query_count": len(query_ids), "candidate_tokens": sum(length for length, _ in lengths.values()),
                   "query_tokens": prep["query_input_tokens"], "max_sample_length": len(max_len_row["input_ids"]),
                   "dimension": candidates.shape[1], "singleton_vs_padded_cosine": padding_cosine,
                   "minimum_candidate_norm": float(np.linalg.norm(candidates, axis=1).min()),
                   "model_load_seconds": model_load_seconds, "verification_and_setup_seconds": setup_seconds,
                   "extraction_wall_seconds": extraction_wall, "cosine_and_sort_seconds": cosine_and_sort_seconds,
                   "round_robin_seconds": round_robin_seconds, "export_seconds": perf_counter() - export_started,
                   "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
                   "sampled_peak_host_rss_bytes": max(row["host_rss_bytes"] for row in read_jsonl(output / "extraction.jsonl")),
                   "peak_sampled_gpu_temp_c": max(temperatures), "device": torch.cuda.get_device_name(),
                   "free_vram_at_start_bytes": free, "total_vram_bytes": total,
                   "representation_bytes": candidates.nbytes + queries.nbytes, "wall_seconds": perf_counter() - started}
        write_new(output / "terminal.json", metrics)
        print(json.dumps(metrics), flush=True)
    except BaseException as error:
        write_new(output / "terminal.json", {"status": "failed", "wall_seconds": perf_counter() - started,
                  "error": repr(error), "traceback": traceback.format_exc()})
        raise


# Restrict selector inputs and outputs to direct children of the artifacts directory.
def artifact_dir(value):
    path = Path(value).resolve()
    if path.parent != ROOT / "artifacts":
        raise argparse.ArgumentTypeError("choose a directory directly under repository artifacts")
    return path


# Prepare tokenized inputs or use previously prepared files to run selection.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare_command = sub.add_parser("prepare")
    prepare_command.add_argument("output", type=artifact_dir)
    run_command = sub.add_parser("select")
    run_command.add_argument("prepared", type=artifact_dir)
    run_command.add_argument("output", type=artifact_dir)
    run_command.add_argument("--full", action="store_true")
    run_command.add_argument("--wall-seconds", type=int, default=720)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    else:
        run(args.prepared, args.output, args.full, args.wall_seconds)


if __name__ == "__main__":
    main()
