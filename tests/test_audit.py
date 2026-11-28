from copy import deepcopy
import hashlib
import json
from itertools import combinations
from pathlib import Path
import random
import re
import subprocess
import sys
from urllib.error import URLError

import pytest

from itm390.audit import audit_datasets, canonical_json, family_id, identified_rows, near_duplicates, normalize_question, validate_partition
from itm390.sources import load_official, pinned_file


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/audit/synthetic.json"


def variant(original, query=None, kind="GSM_AnsAug", response="Synthetic response"):
    return {"type": kind, "query": query or original, "original_question": original, "response": response}


def bundle(meta, train, test=None):
    return {"metamath": meta, "gsm8k_train": [{"question": q} for q in train], "gsm8k_test": [{"question": q} for q in (test or ["unrelated-test"])]}


def meta_details(details):
    return [r for r in details if r["kind"] == "metamath_example"]


def test_variants_share_verified_parent_and_stable_ids():
    data = bundle([variant("parent-alpha"), variant("parent-alpha", "rephrased-alpha", "GSM_Rephrased")], ["parent-alpha"])
    report, details = audit_datasets(data)
    rows = meta_details(details)
    assert {r["parent_family_id"] for r in rows} == {family_id("gsm8k-train", "parent-alpha")}
    assert len({r["example_id"] for r in rows}) == 2
    assert report["counts"]["verified_gsm8k_families"] == 1
    assert report["counts"]["pre_reservation_eligible_examples"] == 2
    assert report["counts"]["eligible_examples_under_proposal"] == 0
    assert report["ready_for_pool_freeze"] is False
    data["metamath"].reverse()
    assert audit_datasets(data) == (report, details)


def test_normalization_preserves_mathematical_distinctions():
    assert normalize_question(" \tCafe\u0301 has 3\nitems. ") == "Café has 3 items."
    for left, right in [("x < 2", "x > 2"), ("x", "X"), ("1.5", "15"), ("-2", "2"), ("x y", "xy"), ("x^2", "x2"), ("1/2", "12"), ("a+b", "a-b")]:
        assert normalize_question(left) != normalize_question(right)


def test_unique_normalized_match_is_distinguished_from_exact():
    report, details = audit_datasets(bundle([variant("  parent\nalpha ")], ["parent alpha"]))
    assert report["counts"]["by_provenance_status"] == {"verified_normalized": 1}
    assert meta_details(details)[0]["parent_family_id"] == family_id("gsm8k-train", "parent alpha")


@pytest.mark.parametrize("parents", [["parent-alpha", "parent-alpha"], ["parent-alpha", "  parent-alpha\n"]])
def test_duplicate_or_normalized_colliding_parents_are_ambiguous(parents):
    report, details = audit_datasets(bundle([variant("parent-alpha")], parents))
    row = meta_details(details)[0]
    assert row["provenance_status"] == "ambiguous_gsm8k_parent"
    assert row["parent_family_id"] is None
    assert len(row["parent_reference_ids"]) == 2
    assert report["counts"]["pre_reservation_eligible_examples"] == 0


def test_unmatched_gsm_math_and_conflicting_labels_stay_unverified():
    rows = [variant("unmatched"), variant("math-only", kind="MATH_AnsAug"), variant("parent-alpha", kind="MATH_Rephrased"), variant("parent-alpha", kind="mystery")]
    report, details = audit_datasets(bundle(rows, ["parent-alpha"]))
    assert report["counts"]["by_provenance_status"] == {
        "source_label_conflict": 1, "unknown_source_type": 1,
        "unmatched_gsm8k_parent": 1, "unverified_math_origin": 1,
    }
    assert all(r["parent_family_id"] is None and not r["pre_reservation_eligible"] for r in meta_details(details))
    assert report["counts"]["by_declared_source"] == {"GSM": 1, "MATH": 2, "unknown": 1}


@pytest.mark.parametrize("field", ["type", "query", "original_question", "response"])
@pytest.mark.parametrize("value", [None, "", 5])
def test_missing_or_invalid_fields_are_reported_and_quarantined(field, value):
    row = variant("parent-alpha")
    row[field] = value
    report, details = audit_datasets(bundle([row], ["parent-alpha"]))
    assert meta_details(details)[0]["missing_fields"] == [field]
    assert report["counts"]["by_provenance_status"] == {"missing_or_invalid_fields": 1}
    assert report["counts"]["pre_reservation_eligible_examples"] == 0


def test_duplicate_example_ids_are_distinct_stable_and_quarantined():
    row = variant("parent-alpha")
    identified = identified_rows([row, deepcopy(row)], "metamath")
    assert len({identifier for identifier, _ in identified}) == 2
    assert identified == identified_rows(list(reversed([row, deepcopy(row)])), "metamath")
    report, details = audit_datasets(bundle([row, row], ["parent-alpha"]))
    assert report["counts"]["duplicate_record_groups"] == 1
    assert all("duplicate_record_review_required" in r["quarantine_reasons"] for r in meta_details(details))


def test_partition_validation_checks_all_boundaries_and_unknown_ids():
    groups = {"query": ["q"], "development": ["d"], "few_shot": ["f"]}
    assert validate_partition(groups, {"c"}, {"q", "d", "f", "c"})["valid"]
    assert not validate_partition(groups, {"q"}, {"q", "d", "f"})["valid"]
    assert not validate_partition({**groups, "development": ["q"]}, set(), {"q", "f"})["valid"]
    assert not validate_partition({**groups, "query": ["unknown"]}, set(), {"q", "d", "f"})["valid"]
    assert not validate_partition({"query": ["q"], "development": ["d"]}, set(), {"q", "d"})["valid"]
    assert not validate_partition({**groups, "query": ["q", "q"]}, set(), {"q", "d", "f"})["valid"]


def reservation_bundle():
    # Full locked group sizes; these invented single-token parents are not real reservations.
    train = [f"uniqueparent{i:04}" for i in range(322)]
    groups = {"query": [family_id("gsm8k-train", q) for q in train[:64]],
              "development": [family_id("gsm8k-train", q) for q in train[64:320]],
              "few_shot": [family_id("gsm8k-train", train[320])]}
    meta = [variant(train[0]), variant(train[0], "paraphrase-query", "GSM_Rephrased"),
            variant(train[64]), variant(train[320]), variant(train[321])]
    return bundle(meta, train), groups


def test_reserved_families_exclude_every_variant_and_keep_candidate_separate():
    data, groups = reservation_bundle()
    report, details = audit_datasets(data, groups)
    assert report["reservation_validation"]["valid"]
    assert report["counts"]["eligible_examples_under_proposal"] == 1
    for row in meta_details(details):
        assert row["eligible_under_proposal"] == (row["parent_family_id"] == family_id("gsm8k-train", "uniqueparent0321"))
    candidate = next(r["example_id"] for r in meta_details(details) if r["eligible_under_proposal"])
    report, _ = audit_datasets(data, {**groups, "candidate_example_ids": [candidate]})
    assert report["reservation_validation"]["candidate_validation"]["valid"]


def test_proposed_excluded_or_unknown_candidates_fail_closed():
    data, groups = reservation_bundle()
    _, details = audit_datasets(data, groups)
    excluded = next(r["example_id"] for r in meta_details(details) if not r["eligible_under_proposal"])
    report, rows = audit_datasets(data, {**groups, "candidate_example_ids": [excluded, "unknown"]})
    assert not report["reservation_validation"]["valid"]
    assert report["counts"]["eligible_examples_under_proposal"] == 0
    assert not any(r["eligible_under_proposal"] for r in meta_details(rows))


def test_wrong_locked_group_sizes_withhold_eligibility():
    data, groups = reservation_bundle()
    groups["query"].pop()
    report, _ = audit_datasets(data, groups)
    assert "query: requires exactly 64 distinct training families" in report["reservation_validation"]["errors"]
    assert report["counts"]["eligible_examples_under_proposal"] == 0


def test_reserved_groups_connected_by_variant_questions_are_rejected():
    data, groups = reservation_bundle()
    data["metamath"].append(variant("uniqueparent0000", "uniqueparent0064", "GSM_Rephrased"))
    report, _ = audit_datasets(data, groups)
    assert not report["reservation_validation"]["valid"]
    assert "query and development are connected by exact/normalized question overlap" in report["reservation_validation"]["errors"]
    assert report["counts"]["eligible_examples_under_proposal"] == 0


def test_candidate_question_overlap_with_reserved_parent_excludes_whole_family():
    data, groups = reservation_bundle()
    data["metamath"].append(variant("uniqueparent0321", "uniqueparent0000", "GSM_Rephrased"))
    report, details = audit_datasets(data, groups)
    assert report["counts"]["eligible_examples_under_proposal"] == 0
    candidate_variants = [r for r in meta_details(details) if r["parent_family_id"] == family_id("gsm8k-train", "uniqueparent0321")]
    assert len(candidate_variants) == 2
    assert all("reserved_query_family_or_question_overlap" in r["quarantine_reasons"] for r in candidate_variants)


def test_test_overlap_propagates_through_all_variants_and_question_bridges():
    data = bundle([variant("parent-alpha", "test-only"), variant("parent-alpha", "bridge-query"),
                   variant("parent-beta", "bridge-query"), variant("parent-beta", "another-query")],
                  ["parent-alpha", "parent-beta"], ["test-only"])
    report, details = audit_datasets(data)
    assert report["counts"]["pre_reservation_eligible_examples"] == 0
    assert all("gsm8k_test_question_overlap" in row["quarantine_reasons"] for row in meta_details(details))
    assert report["overlaps"]["train_test_related_training_families"] == 2


def test_original_test_overlap_and_train_test_reference_overlap_are_detected():
    data = bundle([variant("test-parent"), variant("shared-parent")], ["shared-parent"], ["test-parent", "shared-parent"])
    report, details = audit_datasets(data)
    assert report["overlaps"]["normalized_question_keys_by_boundary"]["gsm8k_test / gsm8k_train"] == 1
    assert all("gsm8k_test_question_overlap" in row["quarantine_reasons"] for row in meta_details(details))


def test_normalized_cross_family_duplicate_queries_are_quarantined():
    data = bundle([variant("parent-alpha", "shared query"), variant("parent-beta", " shared\nquery ")], ["parent-alpha", "parent-beta"])
    report, details = audit_datasets(data)
    assert report["overlaps"]["cross_family_normalized_question_keys"] == 1
    assert all("cross_family_question_overlap" in r["quarantine_reasons"] for r in meta_details(details))


def test_near_duplicates_flag_changed_math_without_assigning_parentage():
    context = " " + " ".join(f"context{i}" for i in range(40))
    parent = "A box contains 7 blue pencils and 4 red pencils." + context
    related = "A box contains 8 blue pencils and 4 red pencils." + context
    data = bundle([variant(parent)], [parent], [related])
    report, details = audit_datasets(data)
    assert family_id("gsm8k-train", parent) != family_id("gsm8k-test", related)
    assert report["near_duplicate_review"]["flagged_cross_family_pairs"] >= 1
    row = meta_details(details)[0]
    assert row["parent_family_id"] == family_id("gsm8k-train", parent)
    assert "near_duplicate_review_required" in row["quarantine_reasons"]
    assert not row["pre_reservation_eligible"]


def test_incomplete_near_duplicate_scan_withholds_all_eligibility():
    context = " " + " ".join(f"context{i}" for i in range(40))
    parent = "A box contains 7 blue pencils and 4 red pencils." + context
    related = "A box contains 8 blue pencils and 4 red pencils." + context
    data = bundle([variant(parent)], [parent], [related])
    report, details = audit_datasets(data, near_pair_limit=0)
    assert report["near_duplicate_review"]["complete"] is False
    assert report["counts"]["pre_reservation_eligible_examples"] == 0
    assert "near_duplicate_scan_incomplete" in meta_details(details)[0]["quarantine_reasons"]


def brute_force_near(texts):
    sets = []
    for text in texts:
        tokens = re.findall(r"\w+|[^\w\s]", text)
        width = min(3, len(tokens))
        sets.append({tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)} if width else set())
    return [(texts[i], texts[j]) for i, j in combinations(range(len(texts)), 2)
            if sets[i] | sets[j] and 100 * len(sets[i] & sets[j]) >= 85 * len(sets[i] | sets[j])]


@pytest.mark.parametrize("seed", range(12))
def test_filtered_near_join_matches_exhaustive_oracle(seed):
    rng = random.Random(seed)
    texts = ["", "a", "a b", "a b a b a b", "a b a b", "x < 2", "x > 2"]
    for _ in range(30):
        tokens = [rng.choice(["X", "x", "1.5", "-", "2", "Café", "<", "+", "w"]) for _ in range(rng.randint(1, 80))]
        texts.append(" ".join(tokens))
        changed = tokens.copy()
        changed[rng.randrange(len(changed))] = "changed"
        texts.extend([" ".join(changed), " ".join(tokens + ["suffix"])])
    texts = sorted(set(texts))
    findings, coverage = near_duplicates(texts, 1_000_000)
    assert coverage["complete"]
    assert findings == sorted(brute_force_near(texts))


def test_filtered_near_join_threshold_boundary_and_limit():
    # Unique tokens make trigram counts equal token counts minus two.
    # The common prefix gives 34 shared / 40 union = exactly 0.85.
    common = " ".join(f"t{i}" for i in range(36))
    texts = sorted([common + " a b c", common + " d e f", common + " d e f g"])
    findings, coverage = near_duplicates(texts, 100)
    assert findings == sorted(brute_force_near(texts))
    assert (texts[0], texts[1]) in findings
    assert (texts[0], texts[2]) not in findings
    _, exhausted = near_duplicates(texts, 0)
    assert not exhausted["complete"]
    _, exact_budget = near_duplicates(texts, coverage["candidate_pairs_checked"])
    assert exact_budget["complete"]


def test_common_trigrams_are_filtered_without_consuming_verification_budget():
    texts = sorted("common boiler plate " + " ".join(f"unique{i}_{j}" for j in range(30)) for i in range(300))
    findings, coverage = near_duplicates(texts, 0)
    assert findings == []
    assert coverage["complete"]
    assert coverage["candidate_pairs_checked"] == 0


def test_reports_ignore_gsm_answers_and_are_deterministic_under_reordering():
    data = json.loads(FIXTURE.read_text())
    first = audit_datasets(data)
    for name in ("metamath", "gsm8k_train", "gsm8k_test"):
        data[name].reverse()
    for row in data["gsm8k_train"] + data["gsm8k_test"]:
        row["answer"] = "MUST NOT ENTER AUDIT"
    assert audit_datasets(data) == first
    assert "MUST NOT ENTER AUDIT" not in canonical_json(first)


@pytest.mark.parametrize("split", ["metamath", "gsm8k_train", "gsm8k_test"])
def test_incomplete_datasets_fail_closed(split):
    data = bundle([variant("parent-alpha")], ["parent-alpha"])
    data[split] = []
    with pytest.raises(ValueError, match="incomplete inputs"):
        audit_datasets(data)


def test_missing_gsm_questions_fail_closed():
    data = bundle([variant("parent-alpha")], ["parent-alpha"])
    data["gsm8k_test"] = [{"answer": "ignored"}]
    with pytest.raises(ValueError, match="missing or invalid questions"):
        audit_datasets(data)


def test_invalid_nested_types_are_quarantined_with_deterministic_reports():
    row = variant("parent-alpha")
    row["type"] = {"b": 2, "a": 1}
    data = bundle([row], ["parent-alpha"])
    first = audit_datasets(data)
    row["type"] = {"a": 1, "b": 2}
    assert audit_datasets(data) == first
    assert first[0]["counts"]["by_type"] == {"<invalid-dict>": 1}
    assert not meta_details(first[1])[0]["pre_reservation_eligible"]


def test_cli_writes_identical_synthetic_reports_and_protects_inputs(tmp_path):
    command = [sys.executable, "-m", "itm390.audit", "--fixture", str(FIXTURE)]
    for number in (1, 2):
        result = subprocess.run(command + ["--output", str(tmp_path / f"summary{number}.json"), "--details", str(tmp_path / f"details{number}.jsonl")], capture_output=True, text=True, check=True)
        assert "Audited 11 MetaMathQA records" in result.stdout
    assert (tmp_path / "summary1.json").read_bytes() == (tmp_path / "summary2.json").read_bytes()
    assert (tmp_path / "details1.jsonl").read_bytes() == (tmp_path / "details2.jsonl").read_bytes()
    result = subprocess.run(command + ["--output", str(FIXTURE), "--details", str(tmp_path / "details.jsonl")], capture_output=True, text=True)
    assert result.returncode == 2


def test_pinned_loader_uses_commit_url_verifies_download_and_reuses_cache(tmp_path, monkeypatch):
    from io import BytesIO
    from itm390 import sources
    payload = b'[{"type":"synthetic"}]'
    spec = {"path": "fixture.json", "sha256": hashlib.sha256(payload).hexdigest()}
    calls = []

    def download(url, timeout):
        calls.append(url)
        return BytesIO(payload)

    monkeypatch.setattr(sources, "urlopen", download)
    path = pinned_file("meta-math/MetaMathQA", "a" * 40, spec, tmp_path)
    assert path.read_bytes() == payload
    assert calls == [f"https://huggingface.co/datasets/meta-math/MetaMathQA/resolve/{'a' * 40}/fixture.json"]
    assert pinned_file("meta-math/MetaMathQA", "a" * 40, spec, tmp_path) == path
    assert len(calls) == 1
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="cached dataset checksum mismatch"):
        pinned_file("meta-math/MetaMathQA", "a" * 40, spec, tmp_path)


def test_failed_download_leaves_no_accepted_dataset(tmp_path, monkeypatch):
    from itm390 import sources
    def blocked(url, timeout):
        raise URLError("403 Forbidden")
    monkeypatch.setattr(sources, "urlopen", blocked)
    with pytest.raises(URLError):
        pinned_file("meta-math/MetaMathQA", "a" * 40, {"path": "data.json", "sha256": "b" * 64}, tmp_path)
    assert not list(tmp_path.rglob("*.json"))
    assert not list(tmp_path.rglob("*.partial"))


def test_checksum_mismatch_never_promotes_partial_download(tmp_path, monkeypatch):
    from io import BytesIO
    from itm390 import sources
    monkeypatch.setattr(sources, "urlopen", lambda url, timeout: BytesIO(b"wrong data"))
    with pytest.raises(ValueError, match="dataset checksum mismatch"):
        pinned_file("meta-math/MetaMathQA", "a" * 40, {"path": "data.json", "sha256": "b" * 64}, tmp_path)
    assert not list(tmp_path.rglob("*.json"))
    assert not list(tmp_path.rglob("*.partial"))


@pytest.mark.parametrize("revision", ["main", "shortsha", "a" * 39])
def test_loader_rejects_unpinned_revisions(tmp_path, revision):
    with pytest.raises(ValueError, match="full 40-character"):
        pinned_file("meta-math/MetaMathQA", revision, {"path": "data.json", "sha256": "b" * 64}, tmp_path)


def test_official_loader_requires_main_config_and_both_splits(tmp_path):
    lock = json.loads((ROOT / "docs/dataset-sources.json").read_text())
    lock["gsm8k"]["config"] = "socratic"
    with pytest.raises(ValueError, match="GSM8K main"):
        load_official(lock, tmp_path)
    lock["gsm8k"]["config"] = "main"
    lock["gsm8k"]["files"] = lock["gsm8k"]["files"][:1]
    with pytest.raises(ValueError, match="both GSM8K splits"):
        load_official(lock, tmp_path)


def test_official_loader_checks_split_file_identity(tmp_path):
    lock = json.loads((ROOT / "docs/dataset-sources.json").read_text())
    lock["gsm8k"]["files"][0]["path"] = "socratic/train-00000-of-00001.parquet"
    with pytest.raises(ValueError, match="main split files correctly"):
        load_official(lock, tmp_path)


def test_official_file_pipeline_projects_questions_only(tmp_path, monkeypatch):
    arrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as parquet
    from io import BytesIO
    from itm390 import sources

    lock = json.loads((ROOT / "docs/dataset-sources.json").read_text())
    payloads = {"MetaMathQA-395K.json": canonical_json([variant("parent-alpha")]).encode()}
    for split in ("train", "test"):
        path = tmp_path / f"{split}.parquet"
        parquet.write_table(arrow.Table.from_pylist([{"question": "parent-alpha" if split == "train" else "test-beta", "answer": "DO NOT USE THIS ANSWER"}]), path)
        payloads[f"main/{split}-00000-of-00001.parquet"] = path.read_bytes()
    for dataset in lock.values():
        if isinstance(dataset, dict):
            for spec in dataset["files"]:
                spec["sha256"] = hashlib.sha256(payloads[spec["path"]]).hexdigest()
    calls = []
    def download(url, timeout):
        calls.append(url)
        relative = url.split("/resolve/", 1)[1].split("/", 1)[1]
        return BytesIO(payloads[relative])
    monkeypatch.setattr(sources, "urlopen", download)
    actual_read_table = parquet.read_table
    columns_read = []
    def question_reader(path, columns):
        columns_read.append(columns)
        return actual_read_table(path, columns=columns)
    monkeypatch.setattr(parquet, "read_table", question_reader)
    data, evidence = load_official(lock, tmp_path / "cache")
    assert len(calls) == 3
    assert evidence == lock
    assert columns_read == [["question"], ["question"]]
    assert data["gsm8k_test"] == [{"question": "test-beta"}]
    assert "DO NOT USE THIS ANSWER" not in canonical_json(audit_datasets(data))
