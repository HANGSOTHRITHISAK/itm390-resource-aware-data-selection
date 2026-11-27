# Test cluster rotation, distance ties and invalid inputs with small synthetic clusters.
import pytest

from itm390.minilm_coverage import coverage_order


def test_nearest_centroid_first_id_ties_and_empty_cluster_skip():
    rows = list(coverage_order(["c", "b", "a", "d"], [0, 2, 0, 2], [1., 2., 1., 0.], 3))
    assert [(row["id"], row["cluster"]) for row in rows] == [("a", 0), ("d", 2), ("c", 0), ("b", 2)]


@pytest.mark.parametrize(("ids", "labels", "distances"), [
    (["a", "a"], [0, 1], [0., 1.]),
    (["a"], [3], [0.]),
    (["a"], [0], [float("nan")]),
    (["a"], [], [1.]),
])
def test_bad_coverage_inputs_fail(ids, labels, distances):
    with pytest.raises(ValueError):
        list(coverage_order(ids, labels, distances, 3))
