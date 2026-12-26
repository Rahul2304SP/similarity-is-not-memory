from lam_harness import metrics


def test_ranks_of_sorted_one_based():
    assert metrics.ranks_of([5, 3, 9, 1], [1, 5]) == [1, 4]


def test_recall_sufficiency_and_last_rank():
    m = metrics.compute_metrics(64, [2, 9, 40], [])
    assert m["last_required_rank"] == 40
    assert m["recall"]["1"] == 0.0
    assert m["recall"]["2"] == 1 / 3
    assert m["recall"]["8"] == 1 / 3
    assert m["recall"]["16"] == 2 / 3
    assert m["recall"]["32"] == 2 / 3
    assert m["sufficiency"]["32"] == 0.0
    m2 = metrics.compute_metrics(64, [2, 9, 30], [])
    assert m2["sufficiency"]["32"] == 1.0 and m2["sufficiency"]["16"] == 0.0
    assert m2["recall"]["32"] == 1.0


def test_k_above_n_items_omitted():
    m = metrics.compute_metrics(16, [3], [])
    assert sorted(m["recall"], key=int) == ["1", "2", "4", "8", "16"]
    assert "32" not in m["sufficiency"]
    m = metrics.compute_metrics(8, [3], [5])
    assert sorted(m["harm"], key=int) == ["1", "2", "4", "8"]


def test_harm_null_without_h():
    m = metrics.compute_metrics(64, [1], [])
    assert m["harm"] is None and m["stale_above_fresh"] is None


def test_harm_and_stale_above_fresh():
    m = metrics.compute_metrics(64, [5], [2, 7])
    assert m["harm"]["1"] == 0.0
    assert m["harm"]["2"] == 1 / 2
    assert m["harm"]["8"] == 2 / 8
    assert m["stale_above_fresh"] is True
    m = metrics.compute_metrics(64, [2], [3, 9])
    assert m["stale_above_fresh"] is False
    assert m["harm"]["4"] == 1 / 4
