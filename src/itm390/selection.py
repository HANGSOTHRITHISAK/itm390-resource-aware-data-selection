# Turn ranked examples and their token counts into a selection under a target budget.
"""Deterministic selection over records with supplied synthetic token counts."""

from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import random

from . import __version__


@dataclass(frozen=True)
class Example:
    id: str
    token_count: int


def validate_examples(examples: Iterable[Example]) -> list[Example]:
    """Materialize records and reject invalid IDs, counts, or duplicate IDs."""
    records = list(examples)
    seen = set()
    for example in records:
        if not isinstance(example.id, str) or not example.id.strip():
            raise ValueError("example IDs must be nonempty strings")
        if example.id in seen:
            raise ValueError(f"duplicate example ID: {example.id!r}")
        if type(example.token_count) is not int or example.token_count <= 0:
            raise ValueError("example token counts must be positive integers")
        seen.add(example.id)
    return records


def random_order(examples: Iterable[Example], seed: int) -> list[Example]:
    """Shuffle a canonical ID ordering without changing global RNG state."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    ordered = sorted(validate_examples(examples), key=lambda example: example.id)
    random.Random(seed).shuffle(ordered)
    return ordered


def nearest_prefix(examples: Iterable[Example], budget: int) -> list[Example]:
    """Select the nearest complete-record prefix; ties favor the shorter one."""
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    ordered = validate_examples(examples)
    total = 0
    for index, example in enumerate(ordered):
        next_total = total + example.token_count
        # Positive counts mean only the prefixes just before and after the crossing can be closest.
        if next_total >= budget:
            length = index if budget - total <= next_total - budget else index + 1
            return ordered[:length]
        total = next_total
    return ordered


def create_manifest(fixture: Path, seed: int, budget: int) -> dict:
    """Hash and parse the same byte snapshot, then describe its selection."""
    raw = fixture.read_bytes()
    examples = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not {"id", "token_count"} <= record.keys():
            raise ValueError(f"fixture line {line_number} needs id and token_count")
        examples.append(Example(record["id"], record["token_count"]))
    selected = nearest_prefix(random_order(examples, seed), budget)
    return {
        "schema_version": 1,
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "selector": "random",
        "seed": seed,
        "selected_ids": [example.id for example in selected],
        "requested_token_count": budget,
        "actual_token_count": sum(example.token_count for example in selected),
        "policies": {
            "ordering": "unicode_code_point_id_sort_then_python_random_shuffle",
            "budget": "nearest_complete_record_prefix",
            "tie_break": "shorter_prefix",
            "empty_prefix_allowed": True,
            "overshoot_allowed": True,
            "token_accounting": "synthetic_fixture_counts_not_training_tokenization",
            "status": "provisional_smoke_test_conventions",
        },
        "environment": {
            "itm390_version": __version__,
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
    }
