# Select examples that represent clusters of similar candidate questions.
"""Original proposal's MiniLM question coverage over the accepted candidate pool."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

from .audit import family_id, fingerprint
from .primary import gpu_temperature
from .random_pilot import read, source_path
from .rds_plus import accepted_inputs, artifact_dir, read_jsonl
from .readiness import ROOT, write_new
from .selection import Example, nearest_prefix
from .sources import file_sha256


# Yield candidates nearest their own cluster centers first, alternating between clusters.
def coverage_order(ids, labels, distances, clusters):
    if len(ids) != len(labels) or len(ids) != len(distances) or len(set(ids)) != len(ids):
        raise ValueError("coverage inputs need aligned unique candidate IDs")
    groups = [[] for _ in range(clusters)]
    for identifier, label, distance in zip(ids, labels, distances, strict=True):
        if not 0 <= int(label) < clusters or not 0 <= float(distance) < float("inf"):
            raise ValueError("invalid cluster or distance")
        groups[int(label)].append((float(distance), identifier))
    # Sorting distance-ID pairs gives equal-distance candidates a repeatable order.
    for group in groups:
        group.sort()
    for rank in range(max(map(len, groups), default=0)):
        for label, group in enumerate(groups):
            if rank < len(group):
                distance, identifier = group[rank]
                yield {"id": identifier, "cluster": label, "distance": distance}


# Embed the approved questions, cluster them and save the selection within the token budget.
def main_run(output, weights, extension):
    started = perf_counter()
    _, draft, assignment, excluded = accepted_inputs()
    decisions = read(extension / "decisions.json")
    settings = decisions["minilm"]
    metadata = read(weights / "hub-metadata.json")
    files = {path.relative_to(weights).as_posix(): file_sha256(path)
             for path in weights.rglob("*") if path.is_file() and path.name != "hub-metadata.json"}
    write_new(output / "started.json", {
        "status": "started", "decisions_sha256": fingerprint(decisions),
        "proposal_sha256": fingerprint(draft), "assignment_sha256": fingerprint(assignment),
        "model_repository": settings["repository"], "model_revision": metadata["sha"], "files": files,
        "thermal_stop_c": 87, "wall_limit_seconds": 2400,
    })
    deadline = started + 2400
    try:
        from ijson import items
        from transformers import AutoModel, AutoTokenizer
        import numpy as np
        import torch
        import psutil

        # Keep clustering dependencies outside the immutable training environment.
        sys.path.insert(0, str(ROOT / "artifacts/minilm-packages"))
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits
        from importlib.metadata import version

        torch.set_num_threads(2)
        torch.manual_seed(decisions["minilm_kmeans_seed"])
        process = psutil.Process()
        pool_ids = sorted(draft["candidate_example_ids"])
        wanted = set(pool_ids)
        lock = read(ROOT / "docs/dataset-sources.json")
        source, source_hash = source_path(lock, "metamath")
        questions = {}
        retrieval_started = perf_counter()
        with source.open("rb") as stream:
            for row in items(stream, "item", use_float=True):
                identifier = f"metamath:{fingerprint(row)}:1"
                if identifier in wanted:
                    if (identifier in questions or not row["type"].startswith("GSM_")
                            or family_id("gsm8k-train", row["original_question"]) in excluded):
                        raise ValueError("accepted MiniLM candidate violates source exclusions")
                    questions[identifier] = row["query"]
        if questions.keys() != wanted:
            raise ValueError("MiniLM questions did not resolve against accepted IDs")
        retrieval_seconds = perf_counter() - retrieval_started
        sentence_config = read(weights / "sentence_bert_config.json")
        pooling = read(weights / "1_Pooling/config.json")
        if sentence_config["max_seq_length"] != settings["max_length"] or not pooling["pooling_mode_mean_tokens"]:
            raise ValueError("MiniLM native tokenization or pooling differs from frozen choices")
        load_started = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        model = AutoModel.from_pretrained(weights, local_files_only=True, torch_dtype=torch.float32).to("cuda").eval()
        torch.cuda.reset_peak_memory_stats()
        load_seconds = perf_counter() - load_started
        vectors, truncations = [], 0
        peak_temp = gpu_temperature()
        token_seconds = extraction_seconds = 0.0
        token_counts = []
        with (output / "embedding-benchmark.jsonl").open("x", encoding="utf-8") as log:
            for offset in range(0, len(pool_ids), settings["batch_size"]):
                if perf_counter() >= deadline:
                    raise TimeoutError("MiniLM extraction limit reached")
                if offset % (settings["batch_size"] * 20) == 0:
                    peak_temp = max(peak_temp, gpu_temperature())
                    if peak_temp >= 87:
                        raise RuntimeError("MiniLM GPU thermal limit reached")
                texts = [questions[identifier] for identifier in pool_ids[offset:offset + settings["batch_size"]]]
                token_started = perf_counter()
                raw = tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)["input_ids"]
                lengths = [len(ids) for ids in raw]
                token_counts.extend(lengths)
                truncations += sum(length > settings["max_length"] for length in lengths)
                batch = tokenizer(texts, truncation=True, max_length=settings["max_length"], padding=True,
                                  return_tensors="pt").to("cuda")
                token_elapsed = perf_counter() - token_started
                token_seconds += token_elapsed
                torch.cuda.synchronize()
                forward_started = perf_counter()
                with torch.inference_mode():
                    hidden = model(**batch).last_hidden_state
                    # Average only real token vectors and scale each question vector to unit length.
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                    embedded = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(embedded.cpu().numpy())
                torch.cuda.synchronize()
                seconds = perf_counter() - forward_started
                extraction_seconds += seconds
                print(json.dumps({"offset": offset, "examples": len(texts), "tokenization_seconds": token_elapsed,
                                  "embedding_seconds": seconds, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                                  "host_rss_bytes": process.memory_info().rss}), file=log, flush=True)
        matrix = np.concatenate(vectors)
        if matrix.shape != (50000, 384) or not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
            raise ValueError("invalid MiniLM question representations")
        # Check that padding does not change the pooled embedding.
        text = questions[pool_ids[0]]
        single = tokenizer(text, truncation=True, max_length=settings["max_length"], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            hidden = model(**single).last_hidden_state
            mask = single["attention_mask"].unsqueeze(-1).float()
            single_vec = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), p=2, dim=1).cpu().numpy()[0]
        singleton_cosine = float(single_vec @ matrix[0])
        if singleton_cosine < 0.99999:
            raise ValueError("MiniLM batched mean pooling differs from singleton")
        print("MiniLM embeddings complete; fitting 128 clusters", flush=True)
        clustering_started = perf_counter()
        with threadpool_limits(limits=2):
            km = KMeans(n_clusters=settings["clusters"], random_state=decisions["minilm_kmeans_seed"],
                        **settings["kmeans"]).fit(matrix)
        clustering_seconds = perf_counter() - clustering_started
        if len(set(km.labels_)) != settings["clusters"]:
            raise ValueError("MiniLM did not produce 128 nonempty clusters")
        ranking_started = perf_counter()
        distances = np.linalg.norm(matrix - km.cluster_centers_[km.labels_], axis=1)
        ordered = list(coverage_order(pool_ids, km.labels_, distances, settings["clusters"]))
        if (len(ordered) != 50000 or {row["id"] for row in ordered} != wanted
                or [row["cluster"] for row in ordered[:128]] != list(range(128))):
            raise ValueError("coverage ordering violates the cluster cycle or accepted pool")
        repeat = list(coverage_order(pool_ids, km.labels_, distances, settings["clusters"]))
        if repeat != ordered:
            raise ValueError("coverage ordering did not reproduce")
        ranking_seconds = perf_counter() - ranking_started
        prep_path = ROOT / "artifacts/rds-plus-prepared-01"
        prep = read(prep_path / "prepared.json")
        if file_sha256(prep_path / "candidates.jsonl") != prep["candidate_file_sha256"]:
            raise ValueError("training token-count source differs from preserved evidence")
        lengths = {row["id"]: (len(row["input_ids"]), row["supervised_tokens"])
                   for row in read_jsonl(prep_path / "candidates.jsonl")}
        if lengths.keys() != wanted:
            raise ValueError("token counts differ from accepted pool")
        # Charge the budget using each full training example's token count.
        selected = nearest_prefix([Example(row["id"], lengths[row["id"]][0]) for row in ordered],
                                  decisions["budget_input_tokens"])
        write_new(output / "selection.json", {
            "ordered_candidates": ordered, "selected_ids": [row.id for row in selected],
            "input_tokens": sum(row.token_count for row in selected),
            "supervised_tokens": sum(lengths[row.id][1] for row in selected),
            "target_tokens": decisions["budget_input_tokens"],
            "cluster_sizes": {str(k): int(v) for k, v in Counter(km.labels_.tolist()).items()},
        })
        np.save(output / "embeddings.npy", matrix, allow_pickle=False)
        np.savez(output / "clustering.npz", labels=km.labels_, centers=km.cluster_centers_, distances=distances)
        write_new(output / "embedding-ids.json", pool_ids)
        write_new(output / "terminal.json", {
            "status": "succeeded", "wall_seconds": perf_counter() - started, "candidate_count": len(pool_ids),
            "dimension": 384, "source_file_sha256": source_hash, "question_retrieval_seconds": retrieval_seconds,
            "model_load_seconds": load_seconds, "tokenization_seconds": token_seconds,
            "gpu_embedding_seconds": extraction_seconds, "clustering_seconds": clustering_seconds,
            "ranking_seconds": ranking_seconds, "clustering_iterations": int(km.n_iter_),
            "clustering_inertia": float(km.inertia_), "nonempty_clusters": len(set(km.labels_)),
            "maximum_raw_minilm_tokens": max(token_counts), "truncated_questions": truncations,
            "singleton_batch_cosine": singleton_cosine, "deterministic_order_reproduced": True,
            "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(), "peak_sampled_temp_c": peak_temp,
            "selector_packages": {name: version(name) for name in ("scikit-learn", "scipy", "joblib", "threadpoolctl")},
            "selected_examples": len(selected), "input_tokens": sum(row.token_count for row in selected),
        })
        print("MiniLM selection complete", flush=True)
    except BaseException as error:
        write_new(output / "terminal.json", {"status": "failed", "error": repr(error),
                  "traceback": traceback.format_exc(), "wall_seconds": perf_counter() - started})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=artifact_dir)
    parser.add_argument("weights", type=Path)
    parser.add_argument("extension", type=artifact_dir)
    args = parser.parse_args()
    args.output.mkdir()
    main_run(args.output, args.weights.resolve(), args.extension)
