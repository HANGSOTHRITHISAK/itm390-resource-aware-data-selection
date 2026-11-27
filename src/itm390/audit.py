# Trace candidate questions back to GSM8K families and report overlaps across splits.
"""Fail-closed provenance and question-overlap audit; never freezes a pool."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
import platform
import re
import unicodedata

from . import __version__
from .sources import file_sha256, load_official


META_FIELDS = ("type", "query", "original_question", "response")
NORMALIZATION = "NFC; trim and collapse ASCII whitespace; preserve case, numbers, punctuation, operators, and TeX"


# Serialize records consistently so field order cannot change their fingerprints.
def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


# Return a content ID for a JSON value.
def fingerprint(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


# Normalize Unicode and whitespace while preserving numbers and mathematical symbols.
def normalize_question(question: str) -> str:
    return re.sub(r"[ \t\r\n\f\v]+", " ", unicodedata.normalize("NFC", question)).strip(" \t\r\n\f\v")


# Identify a question family by source and normalized wording.
def family_id(source: str, question: str) -> str:
    return f"{source}:{fingerprint(normalize_question(question))}"


# Combine a content hash with an occurrence number so identical rows keep distinct IDs.
def identified_rows(rows: list[dict], namespace: str) -> list[tuple[str, dict]]:
    occurrences = Counter()
    identified = []
    for row in sorted(rows, key=canonical_json):
        digest = fingerprint(row)
        occurrences[digest] += 1
        identified.append((f"{namespace}:{digest}:{occurrences[digest]}", row))
    return identified


# Summarize how often the expected text fields are present and usable.
def field_profile(rows: list[dict], fields: tuple[str, ...]) -> dict:
    result = {}
    for field in fields:
        values = [row.get(field) for row in rows]
        strings = [v for v in values if isinstance(v, str) and v.strip()]
        result[field] = {
            "missing_or_null": sum(v is None for v in values),
            "blank_strings": sum(isinstance(v, str) and not v.strip() for v in values),
            "value_types": dict(sorted(Counter(type(v).__name__ for v in values).items())),
            "exact_duplicate_groups": sum(n > 1 for n in Counter(strings).values()),
            "normalized_duplicate_groups": sum(n > 1 for n in Counter(map(normalize_question, strings)).values()),
        }
    return result


# Return counts and errors for the proposed family assignments.
def validate_partition(groups: dict, candidate_families: set[str], known_families: set[str]) -> dict:
    # Check that reserved families stay separate from each other and the candidate pool.
    errors = []
    sets = {}
    for name in ("query", "development", "few_shot"):
        values = groups.get(name)
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            errors.append(f"{name}: expected an explicit list of family IDs")
            values = []
        sets[name] = set(values)
        if len(sets[name]) != len(values):
            errors.append(f"{name}: duplicate family IDs")
        if sets[name] - known_families:
            errors.append(f"{name}: unknown, ambiguous, or test-overlapping training families")
        if sets[name] & candidate_families:
            errors.append(f"candidate families overlap {name}")
    for left, right in combinations(sets, 2):
        if sets[left] & sets[right]:
            errors.append(f"{left} and {right} overlap")
    return {"valid": not errors, "errors": sorted(errors), "counts": {k: len(v) for k, v in sets.items()}}


# Find pairs whose shared token shingles cover at least 85% of their combined set.
def near_duplicates(texts: list[str], pair_limit: int) -> tuple[list[tuple[str, str]], dict]:
    # Exact 0.85 Jaccard join with lossless length/prefix/position filters.
    #
    # All sets use the same rare-first shingle order. A qualifying pair must
    # share a token in prefixes of length n - ceil(0.85*n) + 1: otherwise
    # its earliest shared token leaves fewer than ceil(0.85*n) intersections
    # in at least one set. Length and positional bounds also use integers.
    # The budget counts full set verifications after these necessary filters,
    # rather than every pair sharing a common trigram. No sampling is used.
    if type(pair_limit) is not int or pair_limit < 0:
        raise ValueError("near-pair limit must be a nonnegative integer")
    shingle_ids = {}
    sets = []
    frequency = Counter()
    for text in texts:
        tokens = re.findall(r"\w+|[^\w\s]", text)
        width = min(3, len(tokens))
        shingles = {tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)} if width else set()
        ids = {shingle_ids.setdefault(s, len(shingle_ids)) for s in sorted(shingles)}
        sets.append(ids)
        frequency.update(ids)
    del shingle_ids
    order = {token: rank for rank, token in enumerate(sorted(frequency, key=lambda t: (frequency[t], t)))}
    ranked = [sorted(s, key=order.__getitem__) for s in sets]
    # Visit shorter sets first so the search never has to revisit discarded postings.
    postings = defaultdict(list)
    starts = defaultdict(int)
    findings = []
    checked = 0

    def coverage(complete):
        return {"complete": complete, "candidate_pairs_checked": checked, "pair_limit": pair_limit,
                "algorithm": "exact-prefix-jaccard-v1", "pair_limit_unit": "full_set_verifications",
                "unique_texts": len(texts)}

    for index in sorted(range(len(texts)), key=lambda i: (len(sets[i]), i)):
        size = len(sets[index])
        if not size:
            continue
        minimum_size = (85 * size + 99) // 100
        prefix = ranked[index][:size - minimum_size + 1]
        candidates = {}
        for position, token in enumerate(prefix):
            posting = postings[token]
            start = starts[token]
            while start < len(posting) and len(sets[posting[start][0]]) < minimum_size:
                start += 1
            starts[token] = start
            for previous, previous_position in posting[start:]:
                shared = candidates.get(previous, 0)
                if shared < 0:
                    continue
                shared += 1
                previous_size = len(sets[previous])
                # Rearranging intersection / union >= 0.85 gives the minimum shared shingle count.
                required = (85 * (size + previous_size) + 184) // 185
                upper = shared + min(size - position - 1, previous_size - previous_position - 1)
                candidates[previous] = shared if upper >= required else -1
        for previous in sorted(p for p, shared in candidates.items() if shared > 0):
            if checked == pair_limit:
                return sorted(findings), coverage(False)
            checked += 1
            shared = len(sets[index] & sets[previous])
            union = size + len(sets[previous]) - shared
            if union and shared * 100 >= union * 85:
                left, right = sorted((previous, index))
                findings.append((texts[left], texts[right]))
        for position, token in enumerate(prefix):
            postings[token].append((index, position))
    return sorted(findings), coverage(True)


# Collect every family connected to a reserved or test family through shared questions.
def reachable(graph: dict[str, set[str]], roots: set[str]) -> set[str]:
    visited = set(roots)
    pending = list(roots)
    while pending:
        for neighbor in graph.get(pending.pop(), ()):
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    return visited


# Return the audit summary and the evidence behind each candidate's eligibility.
def audit_datasets(data: dict, groups: dict | None = None, *, near_pair_limit: int = 200_000) -> tuple[dict, list[dict]]:
    if not isinstance(data, dict):
        raise ValueError("dataset bundle must be an object")
    if type(near_pair_limit) is not int or near_pair_limit < 0:
        raise ValueError("near-pair limit must be a nonnegative integer")
    for name in ("metamath", "gsm8k_train", "gsm8k_test"):
        if not isinstance(data.get(name), list) or not data[name] or not all(isinstance(r, dict) for r in data[name]):
            raise ValueError(f"{name} must be a nonempty list of records; incomplete inputs cannot establish eligibility")
    # Use questions alone so overlap decisions are independent of the answers.
    references = {}
    for split in ("train", "test"):
        rows = [{"question": row.get("question")} for row in data[f"gsm8k_{split}"]]
        if any(not isinstance(r["question"], str) or not r["question"].strip() for r in rows):
            raise ValueError(f"GSM8K {split} has missing or invalid questions; audit cannot establish eligibility")
        references[split] = identified_rows(rows, f"gsm8k-{split}")
    train_index = defaultdict(list)
    text_index = defaultdict(set)
    exact_index = defaultdict(set)
    inventory = defaultdict(list)

    def index_text(text: str, category: str, family: str) -> None:
        if isinstance(text, str) and text.strip():
            context = (category, family)
            text_index[normalize_question(text)].add(context)
            exact_index[text].add(context)

    for split, rows in references.items():
        for identifier, row in rows:
            question = row["question"]
            family = family_id(f"gsm8k-{split}", question)
            inventory[family].append(identifier)
            index_text(question, f"gsm8k_{split}", family)
            if split == "train":
                train_index[normalize_question(question)].append((identifier, question, family))

    records = []
    # Match the original question to a training parent before considering rewritten variants.
    for identifier, row in identified_rows(data["metamath"], "metamath"):
        variant = row.get("type")
        source = "GSM" if isinstance(variant, str) and variant.startswith("GSM_") else "MATH" if isinstance(variant, str) and variant.startswith("MATH_") else "unknown"
        original = row.get("original_question")
        observed = family_id(f"observed-{source}", original) if isinstance(original, str) and original.strip() else f"unresolved:{identifier}"
        matches = train_index.get(normalize_question(original), []) if isinstance(original, str) else []
        missing = [field for field in META_FIELDS if not isinstance(row.get(field), str) or not row[field].strip()]
        parent = None
        if missing:
            status = "missing_or_invalid_fields"
        elif source == "MATH":
            status = "source_label_conflict" if matches else "unverified_math_origin"
        elif source == "unknown":
            status = "unknown_source_type"
        elif len(matches) > 1:
            status = "ambiguous_gsm8k_parent"
        elif not matches:
            status = "unmatched_gsm8k_parent"
        else:
            parent = matches[0][2]
            status = "verified_exact" if original == matches[0][1] else "verified_normalized"
        family = parent or observed
        records.append({
            "kind": "metamath_example", "example_id": identifier,
            "type": variant, "declared_source": source, "observed_family_id": observed,
            "parent_family_id": parent, "family_id": family, "provenance_status": status,
            "parent_reference_ids": sorted(match[0] for match in matches),
            "missing_fields": missing,
            "quarantine_reasons": [] if parent else [status],
        })
        index_text(original, "metamath_original", family)
        index_text(row.get("query"), "metamath_query", family)

    # Connect families sharing normalized text so indirect overlap can also be traced.
    graph = defaultdict(set)
    cross_family = set()
    overlap_findings = []
    for text, contexts in sorted(text_index.items()):
        families = sorted({family for _, family in contexts})
        if len(families) > 1:
            cross_family.update(families)
            for other in families[1:]:
                graph[families[0]].add(other)
                graph[other].add(families[0])
            overlap_findings.append({"kind": "cross_family_question", "question_sha256": fingerprint(text), "contexts": sorted(contexts)})
    test_families = {family for family in inventory if family.startswith("gsm8k-test:")}
    test_related = reachable(graph, test_families)
    known_train = {matches[0][2] for matches in train_index.values() if len(matches) == 1} - test_related

    if groups is not None and not isinstance(groups, dict):
        raise ValueError("reservation proposal must be an object")
    validation = validate_partition(groups, set(), known_train) if groups is not None else {
        "valid": False, "errors": ["no reservation proposal supplied"], "counts": {"query": 0, "development": 0, "few_shot": 0}
    }
    if groups is not None:
        for name, expected in (("query", 64), ("development", 256)):
            if validation["counts"][name] != expected:
                validation["errors"].append(f"{name}: requires exactly {expected} distinct training families")
        validation["valid"] = not validation["errors"]
    roots = {name: set(groups.get(name, [])) if groups and isinstance(groups.get(name), list) and all(isinstance(v, str) for v in groups[name]) else set() for name in ("query", "development", "few_shot")}
    protected = {name: reachable(graph, families) for name, families in roots.items()}

    near, near_coverage = near_duplicates(sorted(text_index), near_pair_limit)
    near_families = set()
    near_findings = []
    for left, right in near:
        families = {f for text in (left, right) for _, f in text_index[text]}
        if len(families) > 1:
            near_families.update(families)
            near_findings.append({"kind": "near_duplicate_review", "question_sha256s": [fingerprint(left), fingerprint(right)], "families": sorted(families)})

    if groups is not None:
        for left, right in combinations(roots, 2):
            if protected[left] & roots[right]:
                validation["errors"].append(f"{left} and {right} are connected by exact/normalized question overlap")
        for name, families in roots.items():
            if families & near_families:
                validation["errors"].append(f"{name}: reserved families require near-duplicate review")
        validation["errors"] = sorted(set(validation["errors"]))
        validation["valid"] = not validation["errors"]

    content_counts = Counter(fingerprint(row) for row in data["metamath"])
    pre_reservation_clean = 0
    for record in records:
        family = record["family_id"]
        reasons = record["quarantine_reasons"]
        if family in cross_family:
            reasons.append("cross_family_question_overlap")
        if family in test_related:
            reasons.append("gsm8k_test_question_overlap")
        if family in near_families:
            reasons.append("near_duplicate_review_required")
        if not near_coverage["complete"]:
            reasons.append("near_duplicate_scan_incomplete")
        digest = record["example_id"].split(":")[1]
        if content_counts[digest] > 1:
            reasons.append("duplicate_record_review_required")
        # Track eligibility before reservations to distinguish source problems from split exclusions.
        record["pre_reservation_eligible"] = not reasons
        pre_reservation_clean += not reasons
        for name, families in protected.items():
            if family in families:
                reasons.append(f"reserved_{name}_family_or_question_overlap")
        if not validation["valid"]:
            reasons.append("reservation_proposal_missing_or_invalid")
        record["quarantine_reasons"] = sorted(set(reasons))
        record["eligible_under_proposal"] = not record["quarantine_reasons"]

    if groups is not None and "candidate_example_ids" in groups:
        proposed = groups["candidate_example_ids"]
        if not isinstance(proposed, list) or not all(isinstance(v, str) for v in proposed):
            raise ValueError("candidate_example_ids must be a list of example IDs")
        lookup = {r["example_id"]: r for r in records}
        errors = []
        if len(proposed) != len(set(proposed)):
            errors.append("duplicate proposed candidate IDs")
        if set(proposed) - lookup.keys():
            errors.append("unknown proposed candidate IDs")
        if any(not lookup[v]["eligible_under_proposal"] for v in proposed if v in lookup):
            errors.append("proposed candidates include quarantined or excluded examples")
        validation["candidate_validation"] = {"valid": not errors, "errors": errors, "count": len(proposed)}
        if errors:
            validation["valid"] = False
            for record in records:
                record["eligible_under_proposal"] = False
                record["quarantine_reasons"] = sorted(set(record["quarantine_reasons"] + ["candidate_proposal_invalid"]))

    # Count shared questions for each pair of dataset categories.
    def overlaps(index) -> dict:
        boundaries = Counter()
        for contexts in index.values():
            for pair in combinations(sorted({category for category, _ in contexts}), 2):
                boundaries[" / ".join(pair)] += 1
        return dict(sorted(boundaries.items()))

    verified = [r for r in records if r["parent_family_id"]]
    represented = {r["parent_family_id"] for r in verified}
    projected = {"metamath": data["metamath"], **{f"gsm8k_{s}": [r for _, r in rows] for s, rows in references.items()}}
    summary = {
        "schema_version": 1, "audit_version": "m2-v2",
        "input_content_sha256": {name: fingerprint(sorted(rows, key=canonical_json)) for name, rows in projected.items()},
        "counts": {
            "metamath_examples": len(records), "gsm8k_train_questions": len(references["train"]), "gsm8k_test_questions": len(references["test"]),
            "by_declared_source": dict(sorted(Counter(r["declared_source"] for r in records).items())),
            "by_type": dict(sorted(Counter(r["type"] if isinstance(r["type"], str) else f"<invalid-{type(r['type']).__name__}>" for r in records).items())),
            "by_provenance_status": dict(sorted(Counter(r["provenance_status"] for r in records).items())),
            "observed_families": len({r["observed_family_id"] for r in records}),
            "verified_gsm8k_families": len(represented),
            "unresolved_observed_families": len({r["observed_family_id"] for r in records if not r["parent_family_id"]}),
            "gsm8k_train_families_without_verified_metamath_variants": len({m[0][2] for m in train_index.values()} - represented),
            "duplicate_record_groups": sum(n > 1 for n in content_counts.values()),
            "pre_reservation_eligible_examples": pre_reservation_clean,
            "eligible_examples_under_proposal": sum(r["eligible_under_proposal"] for r in records),
            "quarantine_or_exclusion_reasons": dict(sorted(Counter(reason for r in records for reason in r["quarantine_reasons"]).items())),
        },
        "profiles": {
            "metamath": field_profile(data["metamath"], META_FIELDS),
            **{f"gsm8k_{s}": field_profile([r for _, r in rows], ("question",)) for s, rows in references.items()},
            "metamath_observed_fields": sorted({key for row in data["metamath"] for key in row}),
        },
        "overlaps": {"exact_question_keys_by_boundary": overlaps(exact_index), "normalized_question_keys_by_boundary": overlaps(text_index), "cross_family_normalized_question_keys": len(overlap_findings), "train_test_related_training_families": len(test_related & {m[0][2] for m in train_index.values()})},
        "near_duplicate_review": {**near_coverage, "flagged_cross_family_pairs": len(near_findings)},
        "reservation_validation": validation,
        "policies": {
            "normalization": NORMALIZATION,
            "ids": "SHA-256 of canonical JSON content; duplicate-row occurrence suffix; normalized source-namespaced family hashes",
            "parent_mapping": "one normalized GSM8K train row only, with GSM type label; exact vs normalized evidence recorded",
            "math_provenance": "observed grouping only; no independent MATH parent corpus verified",
            "near_duplicates": "case-sensitive token trigram set Jaccard >= 0.85; punctuation and numeric tokens retained; review only",
            "near_scan_incomplete": "all eligibility withheld when the pair limit is exhausted",
            "exclusions": "whole families; transitive exact/normalized question overlaps with test and proposed reservations; cross-family and near matches quarantined",
            "test_usage": "questions only for exclusion checks; no answers or performance used",
        },
        "ready_for_pool_freeze": False,
        "outstanding_decisions": [
            "Complete the pinned full-corpus audit and inspect unresolved provenance and overlap findings.",
            "Independently verify MATH-origin families or explicitly approve their continued quarantine.",
            "Review the conservative normalization, near-duplicate signal and duplicate-row policy; these are provisional audit rules.",
            "Approve 64 query and 256 development training families, and explicitly declare all few-shot families.",
            "Confirm approximately 50000 eligible examples remain after exclusions; M2 does not select or freeze them.",
        ],
        "environment": {"itm390_version": __version__, "python_version": platform.python_version(), "unicode_version": unicodedata.unidata_version},
    }
    family_details = [{"kind": "gsm8k_family", "family_id": family, "reference_ids": sorted(ids), "unique_reference": len(ids) == 1, "test_related": family in test_related} for family, ids in sorted(inventory.items())]
    return summary, sorted(records, key=lambda r: r["example_id"]) + family_details + overlap_findings + near_findings


# Audit either a synthetic fixture or the pinned sources and write the summary and details.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", type=Path, help="synthetic JSON bundle with metamath and GSM8K question lists")
    source.add_argument("--official", action="store_true")
    parser.add_argument("--sources", type=Path, default=Path("docs/dataset-sources.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/pinned"))
    parser.add_argument("--reservations", type=Path, help="proposed family groups, never chosen automatically")
    parser.add_argument("--near-pair-limit", type=int, default=200_000)
    parser.add_argument("--output", type=Path, required=True, help="small JSON summary")
    parser.add_argument("--details", type=Path, required=True, help="ignored per-example/family/review JSONL")
    args = parser.parse_args()
    try:
        inputs = [p.resolve() for p in (args.fixture, args.sources, args.reservations) if p]
        outputs = [args.output.resolve(), args.details.resolve()]
        if outputs[0] == outputs[1] or any(p in inputs for p in outputs):
            raise ValueError("audit output paths must be distinct from each other and the inputs")
        groups = json.loads(args.reservations.read_text(encoding="utf-8")) if args.reservations else None
        if args.official:
            data, lock = load_official(json.loads(args.sources.read_text(encoding="utf-8")), args.cache)
            evidence = {"mode": "official_pinned", "sources": lock}
        else:
            data = json.loads(args.fixture.read_text(encoding="utf-8"))
            evidence = {"mode": "synthetic", "fixture_sha256": file_sha256(args.fixture)}
        summary, details = audit_datasets(data, groups, near_pair_limit=args.near_pair_limit)
        summary["evidence"] = evidence
        for path in (args.output, args.details):
            path.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with args.details.open("w", encoding="utf-8") as stream:
            for record in details:
                stream.write(canonical_json(record) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Audited {summary['counts']['metamath_examples']} MetaMathQA records; ready for pool freeze: false; summary: {args.output}")


if __name__ == "__main__":
    main()
