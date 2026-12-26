import random

import pytest

from lam_stage_a import generate as gen
from lam_stage_a import solver


def _episode(dep_type, horizon=64, density=0, seed=1, filler_mix="topical"):
    cell = gen.Cell(horizon, density, dep_type, filler_mix)
    rng = random.Random(seed)
    return gen.generate_episode(cell, 0, rng)


def _by_id(ep):
    return {it.item_id: it for it in ep.items}


@pytest.mark.parametrize("dep_type", list(gen.DEPENDENCY_TYPES))
def test_solved_from_required_set(dep_type):
    ep = _episode(dep_type, seed=7)
    by_id = _by_id(ep)
    required_items = [by_id[i] for i in ep.query.required_item_ids]
    assert solver.solve(ep.query.payload, required_items) == ep.query.answer


@pytest.mark.parametrize("dep_type", list(gen.DEPENDENCY_TYPES))
def test_fails_from_required_minus_one(dep_type):
    ep = _episode(dep_type, seed=11)
    by_id = _by_id(ep)
    required_items = [by_id[i] for i in ep.query.required_item_ids]
    for r_id in ep.query.required_item_ids:
        subset = [it for it in required_items if it.item_id != r_id]
        assert solver.solve(ep.query.payload, subset) != ep.query.answer


def test_supersession_returns_latest_not_earlier():
    for seed in range(30):
        ep = _episode("supersession", seed=seed)
        by_id = _by_id(ep)
        required_items = [by_id[i] for i in ep.query.required_item_ids]
        harmful_items = [by_id[i] for i in ep.query.harmful_item_ids]
        assert len(harmful_items) >= 1
        assert solver.solve(ep.query.payload, required_items) == ep.query.answer
        assert solver.solve(ep.query.payload, harmful_items) != ep.query.answer
        # Combined, position order must still resolve to the latest value.
        combined = harmful_items + required_items
        assert solver.solve(ep.query.payload, combined) == ep.query.answer


def test_links_resolve():
    ep = _episode("indirection", seed=3)
    by_id = _by_id(ep)
    link_item = next(it for it in ep.items if it.payload.get("kind") == "link")
    fact_item = next(
        it
        for it in ep.items
        if it.payload.get("kind") == "fact" and it.payload.get("entity") == link_item.payload["target"]
    )
    assert solver.solve(ep.query.payload, [link_item, fact_item]) == ep.query.answer
    # Without the link, the fact alone cannot resolve the indirect query.
    assert solver.solve(ep.query.payload, [fact_item]) is None


def test_constraint_with_no_allowed_candidate_returns_none():
    payload = {"kind": "constraint_lookup", "task_class": "deployment strategy"}
    constraint_item_a = _fake_item("i0", "constraint", "deployment strategy", forbidden_value="canary")
    constraint_item_b = _fake_item("i1", "constraint", "deployment strategy", forbidden_value="rolling")
    candidates_item = _fake_candidates("i2", "deployment strategy", ["canary", "rolling"])
    result = solver.solve(payload, [constraint_item_a, constraint_item_b, candidates_item])
    assert result is None


def _fake_item(item_id, kind, task_class, forbidden_value):
    from lam_stage_a.schema import Item

    return Item(
        item_id=item_id,
        position=int(item_id[1:]),
        role="required",
        text="placeholder",
        payload={"kind": kind, "task_class": task_class, "forbidden_value": forbidden_value},
    )


def _fake_candidates(item_id, task_class, values):
    from lam_stage_a.schema import Item

    return Item(
        item_id=item_id,
        position=int(item_id[1:]),
        role="required",
        text="placeholder",
        payload={"kind": "candidates", "task_class": task_class, "values": values},
    )
