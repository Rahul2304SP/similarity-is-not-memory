import math

import numpy as np

from lam_harness import arms


def make_ep(n=6, required=(2,), texts=None, query="alpha beta", episode_id="e1"):
    texts = texts or [f"filler {i}" for i in range(n)]
    return {
        "episode_id": episode_id,
        "items": [{"item_id": f"i{p}", "position": p, "role": "filler", "text": texts[p]} for p in range(n)],
        "query": {"text": query, "required_item_ids": [f"i{p}" for p in required]},
    }


def test_recency_exact():
    assert arms.recency(make_ep(5)) == [4, 3, 2, 1, 0]


def test_oracle_exact_and_recall_one_at_r():
    ep = make_ep(7, required=(1, 4, 2))
    order = arms.oracle(ep)
    assert order == [4, 2, 1, 6, 5, 3, 0]
    assert set(order[:3]) == {1, 2, 4}


def test_random_same_seed_same_episode_identical_and_other_episode_differs():
    ep = make_ep(40)
    a = arms.random_arm(ep, 1001)
    b = arms.random_arm(ep, 1001)
    assert a == b and sorted(a) == list(range(40))
    other = make_ep(40, episode_id="e2")
    assert arms.random_arm(other, 1001) != a
    assert arms.random_arm(ep, 1002) != a


def test_similarity_ties_go_to_later_position():
    ep = make_ep(4)
    vecs = np.array([[1, 0], [0, 1], [1, 0], [0.5, 0.5]], dtype=np.float32)
    q = np.array([1, 0], dtype=np.float32)
    # positions 0 and 2 tie at score 1.0, the later (2) wins; then 3 at 0.5; then 1 at 0.0
    assert arms.similarity(ep, vecs, q) == [2, 0, 3, 1]


def test_similarity_all_equal_is_recency():
    ep = make_ep(5)
    vecs = np.ones((5, 3), dtype=np.float32)
    assert arms.similarity(ep, vecs, np.ones(3, dtype=np.float32)) == [4, 3, 2, 1, 0]


def test_bm25_three_item_worked_example():
    # Items: "cat dog", "cat cat bird", "fish". Query "cat bird". k1=1.5, b=0.75.
    ep = make_ep(3, texts=["cat dog", "cat cat bird", "fish"], query="Cat, bird!")
    N, avgdl = 3, (2 + 3 + 1) / 3
    idf_cat = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    idf_bird = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))

    def term(idf, f, dl):
        return idf * f * 2.5 / (f + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))

    expected = [term(idf_cat, 1, 2), term(idf_cat, 2, 3) + term(idf_bird, 1, 3), 0.0]
    scores = arms.bm25_scores(ep)
    for got, want in zip(scores, expected):
        assert abs(got - want) < 1e-12
    assert arms.bm25(ep) == [1, 0, 2]


def test_bm25_ties_go_to_later_position():
    ep = make_ep(3, texts=["red", "blue", "red"], query="green")
    assert arms.bm25(ep) == [2, 1, 0]


def test_bm25_tokenisation_lowercase_letters_digits():
    assert arms.tokenize_bm25("Rollback-Plan v2, 10 s!") == ["rollback", "plan", "v2", "10", "s"]


def test_bm25_scores_one_ulp_apart_still_tie_and_the_later_position_ranks_first(monkeypatch):
    # fix round 2 M2: mathematically equal scores that differ by floating point noise must tie
    s = 2.938647476621593
    bumped = float(np.nextafter(s, np.inf))
    assert bumped != s and abs(bumped - s) < 1e-15
    ep = make_ep(3, texts=["red", "blue", "green"], query="x")
    monkeypatch.setattr(arms, "bm25_scores", lambda e: [bumped, s, 0.0])  # position 0 is one ulp higher than position 1
    assert arms.bm25(ep) == [1, 0, 2]
    monkeypatch.setattr(arms, "bm25_scores", lambda e: [s, bumped, 0.0])
    assert arms.bm25(ep) == [1, 0, 2]
    # a real difference still wins over the later position
    monkeypatch.setattr(arms, "bm25_scores", lambda e: [s + 1e-6, s, 0.0])
    assert arms.bm25(ep) == [0, 1, 2]
