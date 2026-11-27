# Check seeded ordering, whole-example budget boundaries and invalid fixture handling.
import random

import pytest

from itm390.selection import Example, create_manifest, nearest_prefix, random_order


def test_seeded_order_is_repeatable_and_independent_of_input_order():
    examples = [Example(f"id-{i:02}", i + 1) for i in range(20)]
    original = examples.copy()
    state = random.getstate()
    first = random_order(examples, seed=42)
    assert first == random_order(examples, seed=42)
    assert first == random_order(reversed(examples), seed=42)
    assert first == random_order(examples[7:] + examples[:7], seed=42)
    assert examples == original
    assert random.getstate() == state
    assert len(first) == len({example.id for example in first}) == len(examples)
    assert set(first) == set(examples)
    assert first != random_order(examples, seed=43)


@pytest.mark.parametrize(
    ("budget", "expected_ids"),
    [(0, []), (2, []), (4, ["a"]), (6, ["a"]), (10, ["a", "b"]),
     (11, ["a", "b", "c"]), (20, ["a", "b", "c"])],
)
def test_nearest_prefix_boundaries(budget, expected_ids):
    examples = [Example("a", 4), Example("b", 6), Example("c", 1)]
    selected = nearest_prefix(examples, budget)
    assert [example.id for example in selected] == expected_ids
    assert selected == examples[:len(selected)]


def test_nearest_prefix_matches_all_prefix_oracle():
    examples = [Example("a", 3), Example("b", 8), Example("c", 2), Example("d", 7)]
    # Enumerate all prefixes as an independent check on the faster budget-crossing rule.
    prefixes = [examples[:i] for i in range(len(examples) + 1)]
    for budget in range(25):
        expected = min(
            prefixes,
            key=lambda prefix: (abs(sum(e.token_count for e in prefix) - budget), len(prefix)),
        )
        assert nearest_prefix(examples, budget) == expected


def test_selection_never_skips_an_oversized_record_for_a_later_fit():
    examples = [Example("a", 4), Example("b", 100), Example("c", 1)]
    assert nearest_prefix(examples, 5) == examples[:1]


def test_empty_pool():
    assert random_order([], seed=42) == []
    assert nearest_prefix([], 25) == []


@pytest.mark.parametrize("selector", [lambda rows: random_order(rows, 42), lambda rows: nearest_prefix(rows, 1)])
def test_duplicate_ids_are_rejected(selector):
    with pytest.raises(ValueError, match="duplicate example ID"):
        selector([Example("a", 4), Example("a", 6)])


@pytest.mark.parametrize("count", [0, -1, 1.5, True, False, "7", None])
@pytest.mark.parametrize("selector", [lambda rows: random_order(rows, 42), lambda rows: nearest_prefix(rows, 1)])
def test_invalid_token_counts_are_rejected_even_after_budget_crossing(count, selector):
    with pytest.raises(ValueError, match="positive integers"):
        selector([Example("valid", 10), Example("invalid", count)])


@pytest.mark.parametrize("example_id", ["", " ", None, 1])
def test_invalid_ids_are_rejected(example_id):
    with pytest.raises(ValueError, match="nonempty strings"):
        random_order([Example(example_id, 1)], seed=42)


@pytest.mark.parametrize("budget", [-1, True, 2.5, "10"])
def test_invalid_budgets_are_rejected(budget):
    with pytest.raises(ValueError, match="nonnegative integer"):
        nearest_prefix([Example("a", 1)], budget)


@pytest.mark.parametrize("seed", [True, 2.5, "42"])
def test_invalid_seeds_are_rejected(seed):
    with pytest.raises(ValueError, match="seed must be an integer"):
        random_order([Example("a", 1)], seed)



@pytest.mark.parametrize("content", ['{"id":"a"}\n', '[]\n', 'not json\n', '{"id":"a","token_count":true}\n'])
def test_malformed_fixture_is_rejected(tmp_path, content):
    fixture = tmp_path / "invalid.jsonl"
    fixture.write_text(content)
    with pytest.raises(ValueError):
        create_manifest(fixture, seed=42, budget=25)

