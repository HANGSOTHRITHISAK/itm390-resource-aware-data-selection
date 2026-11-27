# Check similarity ranking, weighted pooling and paired training plans on small inputs.
import pytest

from itm390.audit import family_id
from itm390.primary import run_manifest
from itm390.rds_plus import batch_ranges, bucket, cosine_rank, round_robin, validate_candidate, weighted_pool
from itm390.selection import Example, nearest_prefix


def test_cosine_round_robin_is_query_ordered_deduplicated_and_id_tied():
    np = pytest.importorskip("numpy")
    query_ids = ["q-b", "q-a"]
    query = np.array([[3, 0], [0, 1]], dtype=np.float32)
    ids = ["c", "b", "a", "d"]
    vectors = np.array([[1, 1], [2, 0], [1, 0], [0, 4]], dtype=np.float32)
    names, scores, rankings = cosine_rank(query_ids, query, ids, vectors)
    selected = list(round_robin(query_ids, names, scores, rankings))
    assert [(row["query_family_id"], row["id"]) for row in selected] == [
        ("q-b", "a"), ("q-a", "d"), ("q-b", "b"), ("q-a", "c"),
    ]
    assert selected[0]["cosine"] == selected[1]["cosine"] == 1
    assert list(round_robin(query_ids, *cosine_rank(query_ids, query, ids[::-1], vectors[::-1]))) == selected
    assert [row.id for row in nearest_prefix([Example(row["id"], 10) for row in selected], 25)] == ["a", "d"]


def test_cosine_rejects_zero_representation():
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="invalid representation"):
        cosine_rank(["q"], [[1, 0]], ["a"], np.array([[0, 0]], dtype=np.float32))


def test_source_family_exclusion_and_duplicate_identity():
    row = {"original_question": "A source question", "type": "GSM_Rephrased"}
    family = family_id("gsm8k-train", row["original_question"])
    assert validate_candidate(row, "id", set(), set()) == family
    for seen, excluded in (({"id"}, set()), (set(), {family})):
        with pytest.raises(ValueError, match="ineligible or duplicate"):
            validate_candidate(row, "id", seen, excluded)
    with pytest.raises(ValueError, match="ineligible or duplicate"):
        validate_candidate({**row, "type": "MATH_Rephrased"}, "id", set(), set())


def test_extraction_batch_bounds_include_long_records():
    rows = [{"input_ids": [0] * length} for length in [512] * 16 + [1024] * 9 + [2049]]
    batches = list(batch_ranges(rows))
    assert [len(batch) for batch in batches] == [16, 8, 2]
    assert [row for batch in batches for row in batch] == rows
    assert [bucket(length) for length in (128, 129, 2048, 2049)] == [128, 256, 2048, 2049]


def test_weighted_mean_excludes_padding_and_weights_later_tokens():
    torch = pytest.importorskip("torch")
    # A large value at the padded position makes a missing mask easy to detect.
    hidden = torch.tensor([[[2., 1.], [8., 4.], [500., 500.]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.equal(weighted_pool(hidden, mask), torch.tensor([[6., 3.]]))


def test_paired_primary_manifest_keeps_rds_ids_and_counts_fixed():
    selected = ["b", "a", "c"]
    lengths = {"a": (12, 9), "b": (8, 4), "c": (16, 11)}
    rds_a = run_manifest("rds-plus", "a", selected, lengths, 35, 12.0, 3.0)
    rds_b = run_manifest("rds-plus", "b", selected, lengths, 35, 12.0, 3.0)
    random_a = run_manifest("random", "a", selected, lengths, 35, 1.0, 3.0)
    assert rds_a["training_seed"] == random_a["training_seed"] != rds_b["training_seed"]
    assert rds_a["selection_seed"] is None and random_a["selection_seed"] is not None
    for run in (rds_a, rds_b):
        assert run["selected_ids"] == selected
        assert set(run["training_order_ids"]) == set(selected)
        assert (run["input_tokens"], run["input_token_delta"], run["supervised_tokens"]) == (36, 1, 24)
        assert run["standalone_selection_seconds"] == 15.0
