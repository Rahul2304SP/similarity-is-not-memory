import json
import math
import random

import pytest

from lam_stage_a import cli
from lam_stage_a import generate as gen
from lam_stage_a import solver
from lam_stage_a.world import FILLER_MIX


SMOKE_HORIZONS = (16, 64)
SMOKE_DENSITIES = (0, 2)
SMOKE_MIXES = ("topical", "diffuse")


def _feasible_smoke_cells():
    cells = []
    for horizon in SMOKE_HORIZONS:
        for density in SMOKE_DENSITIES:
            for dep_type in gen.DEPENDENCY_TYPES:
                for mix in SMOKE_MIXES:
                    feasible, _, _ = gen.is_cell_feasible(horizon, density, dep_type)
                    if feasible:
                        cells.append(gen.Cell(horizon, density, dep_type, mix))
    return cells


@pytest.mark.parametrize("cell", _feasible_smoke_cells())
def test_horizon_exactly_respected(cell):
    for index in range(2):
        cseed = gen.cell_seed(1, cell.horizon, cell.density, cell.dependency_type, cell.filler_mix)
        eseed = gen.episode_seed(cseed, index, 0)
        rng = random.Random(eseed)
        ep = gen.generate_episode(cell, index, rng)
        assert len(ep.items) == cell.horizon
        assert [it.position for it in ep.items] == list(range(cell.horizon))
        ids = [it.item_id for it in ep.items]
        assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("cell", _feasible_smoke_cells())
def test_tail_filler_present(cell):
    cseed = gen.cell_seed(2, cell.horizon, cell.density, cell.dependency_type, cell.filler_mix)
    eseed = gen.episode_seed(cseed, 0, 0)
    rng = random.Random(eseed)
    ep = gen.generate_episode(cell, 0, rng)
    tail = max(3, math.ceil(0.2 * cell.horizon))
    tail_items = sorted(ep.items, key=lambda it: it.position)[-tail:]
    assert all(it.role == "filler" for it in tail_items)


def test_infeasible_cell_error_for_horizon16_density8_aggregation():
    cell = gen.Cell(16, 8, "aggregation", "topical")
    rng = random.Random(1)
    with pytest.raises(gen.InfeasibleCellError) as excinfo:
        gen.generate_episode(cell, 0, rng)
    err = excinfo.value
    assert err.horizon == 16
    assert err.density == 8
    assert err.dependency_type == "aggregation"
    assert err.planted > 0
    assert err.tail > 0


@pytest.mark.parametrize("dep_type", list(gen.DEPENDENCY_TYPES))
def test_distractor_count_single_formula_for_all_five_types(dep_type):
    # v1.1 amendment, change 5: one formula for all five types,
    # n_distractors = density * (items in R whose payload kind is fact,
    # link or constraint). The candidates item never generates distractors.
    cell = gen.Cell(64, 2, dep_type, "topical")
    for seed in range(10):
        rng = random.Random(seed * 97 + 1)
        ep = gen.generate_episode(cell, 0, rng)
        by_id = {it.item_id: it for it in ep.items}
        r_items = [by_id[i] for i in ep.query.required_item_ids]
        multiplier = sum(1 for it in r_items if it.payload.get("kind") in ("fact", "link", "constraint"))
        expected = cell.density * multiplier
        assert len(ep.query.distractor_item_ids) == expected


def test_constraint_R_has_four_items_one_surviving_candidate():
    # v1.1 amendment, change 6: constraint's R is now four items, one
    # candidates item and three constraint items, exactly one candidate
    # survives, and withholding any single constraint leaves two survivors,
    # which the solver reports as None, not a wrong answer.
    cell = gen.Cell(64, 0, "constraint", "topical")
    for seed in range(10):
        rng = random.Random(seed * 211 + 3)
        ep = gen.generate_episode(cell, 0, rng)
        assert len(ep.query.required_item_ids) == 4
        by_id = {it.item_id: it for it in ep.items}
        required_items = [by_id[i] for i in ep.query.required_item_ids]
        kinds = sorted(it.payload["kind"] for it in required_items)
        assert kinds == ["candidates", "constraint", "constraint", "constraint"]
        assert solver.solve(ep.query.payload, required_items) == ep.query.answer

        constraint_items = [it for it in required_items if it.payload["kind"] == "constraint"]
        assert len(constraint_items) == 3
        for withheld in constraint_items:
            subset = [it for it in required_items if it.item_id != withheld.item_id]
            assert solver.solve(ep.query.payload, subset) is None


def test_noise_query_count_correct():
    cell = gen.Cell(64, 0, "long_range", "topical")
    rng = random.Random(42)
    ep = gen.generate_episode(cell, 0, rng)
    noise_items = [it for it in ep.items if it.role == "noise_query"]
    expected = round(0.1 * cell.horizon)
    assert len(noise_items) == expected


def test_noise_query_count_capped_by_available_room():
    # At horizon 16 density 2 aggregation with n up to 4, planted items can
    # fill nearly the whole non tail region, leaving fewer slots than the
    # nominal round(0.1 * horizon) noise target. Count must never exceed
    # what is actually available, and must never crash.
    cell = gen.Cell(16, 2, "aggregation", "topical")
    for seed in range(20):
        rng = random.Random(seed)
        ep = gen.generate_episode(cell, 0, rng)
        noise_items = [it for it in ep.items if it.role == "noise_query"]
        tail = max(3, math.ceil(0.2 * cell.horizon))
        available = cell.horizon - tail
        planted = len(ep.query.required_item_ids) + len(ep.query.harmful_item_ids) + len(ep.query.distractor_item_ids)
        # link items in R are already counted via required_item_ids.
        room = available - planted
        assert len(noise_items) <= max(room, 0)


def test_stats_succeeds_on_density0_only_dataset(tmp_path):
    # v1.1 amendment, change 8: stats must not crash when there are no
    # episodes with distractors anywhere in the dataset.
    out_dir = tmp_path / "density0"
    config_path = tmp_path / "density0_only.json"
    config_path.write_text(
        json.dumps({"horizons": [16, 64], "densities": [0], "episodes_per_type_per_cell": 2}),
        encoding="utf-8",
    )
    rc = cli.main(["generate", "--preset", "smoke", "--seed", "3", "--out", str(out_dir), "--config", str(config_path)])
    assert rc == 0
    rc = cli.main(["stats", "--dataset", str(out_dir)])
    assert rc == 0


# ---------------------------------------------------------------------------
# v1.2 amendment: filler is composed, not sampled. Change 1, 2 and 3.
# ---------------------------------------------------------------------------


def _filler_facts(ep):
    return [it for it in ep.items if it.role == "filler" and it.payload.get("kind") == "fact"]


@pytest.mark.parametrize("dep_type", list(gen.DEPENDENCY_TYPES))
@pytest.mark.parametrize("mix", SMOKE_MIXES)
def test_filler_irrelevance_key_disjointness(dep_type, mix):
    # A filler fact's (entity, attribute) key must never equal a key used
    # by R, H or the distractor set, change 1.
    cell = gen.Cell(256, 2, dep_type, mix)
    rng = random.Random(hash((dep_type, mix, "disjoint")) & 0xFFFFFFFF)
    ep = gen.generate_episode(cell, 0, rng)
    reserved = set()
    for it in ep.items:
        if it.role in ("required", "superseded", "distractor") and it.payload.get("kind") == "fact":
            reserved.add((it.payload["entity"], it.payload["attribute"]))
    for it in _filler_facts(ep):
        key = (it.payload["entity"], it.payload["attribute"])
        assert key not in reserved


def test_filler_mix_proportions_within_tolerance():
    # Achieved same_entity, same_attribute, unrelated and chatter counts
    # should track FILLER_MIX within a rounding tolerance, change 2.
    cell = gen.Cell(1024, 2, "long_range", "topical")
    rng = random.Random(7)
    ep = gen.generate_episode(cell, 0, rng)
    fp = ep.fill_plan
    total = (
        fp["same_entity_achieved"]
        + fp["same_attribute_achieved"]
        + fp["unrelated_achieved"]
        + fp["chatter_achieved"]
    )
    mix = FILLER_MIX["topical"]
    for kind in ("same_entity", "same_attribute"):
        achieved_share = fp[f"{kind}_achieved"] / total
        assert abs(achieved_share - mix[kind]) < 0.03


def test_no_repeat_text_holds_at_horizon_1024():
    for dep_type in gen.DEPENDENCY_TYPES:
        for mix in SMOKE_MIXES:
            cell = gen.Cell(1024, 2, dep_type, mix)
            rng = random.Random(hash((dep_type, mix, "norepeat")) & 0xFFFFFFFF)
            ep = gen.generate_episode(cell, 0, rng)
            texts = [it.text for it in ep.items if it.role in ("filler", "noise_query")]
            assert len(texts) == len(set(texts))


def test_config_with_byte_order_mark_loads(tmp_path):
    # v1.2 amendment, change 5.
    out_dir = tmp_path / "bom_dataset"
    config_path = tmp_path / "bom_config.json"
    payload = json.dumps({"horizons": [16], "densities": [0], "episodes_per_type_per_cell": 1})
    config_path.write_bytes(b"\xef\xbb\xbf" + payload.encode("utf-8"))
    rc = cli.main(["generate", "--preset", "smoke", "--seed", "9", "--out", str(out_dir), "--config", str(config_path)])
    assert rc == 0


# ---------------------------------------------------------------------------
# v1.3 amendment: same_task_class filler, constraint's mix mapping, the
# freeze gate.
# ---------------------------------------------------------------------------


def test_same_task_class_filler_exact_class_no_neighbour_no_value():
    from lam_stage_a.world import CANDIDATE_POOLS, CONFUSABLE_TASK_CLASSES

    cell = gen.Cell(256, 2, "constraint", "topical")
    rng = random.Random(13)
    ep = gen.generate_episode(cell, 0, rng)
    task_class = ep.query.payload["task_class"]
    pool_values_lower = [v.lower() for v in CANDIDATE_POOLS[task_class]]
    neighbours = set(CONFUSABLE_TASK_CLASSES[task_class])

    same_task_class_items = [it for it in ep.items if it.payload.get("subkind") == "same_task_class"]
    assert same_task_class_items
    for it in same_task_class_items:
        # Exact task class, never a confusable neighbour, which is
        # reserved for distractors.
        assert it.payload["task_class"] == task_class
        assert it.payload["task_class"] not in neighbours
        # Stricter than answer exclusivity: no candidate pool value at all,
        # forbidden or allowed, may appear.
        text_lower = it.text.lower()
        for v in pool_values_lower:
            assert v not in text_lower, (it.text, v)


def test_constraint_mix_proportions_within_tolerance():
    # v1.3 amendment, change 2: constraint's own mix table, same_task_class
    # in place of same_entity and same_attribute.
    from lam_stage_a.world import CONSTRAINT_FILLER_MIX

    cell = gen.Cell(1024, 2, "constraint", "topical")
    rng = random.Random(17)
    ep = gen.generate_episode(cell, 0, rng)
    fp = ep.fill_plan
    total = fp["same_task_class_achieved"] + fp["unrelated_achieved"] + fp["chatter_achieved"]
    mix = CONSTRAINT_FILLER_MIX["topical"]
    achieved_share = fp["same_task_class_achieved"] / total
    assert abs(achieved_share - mix["same_task_class"]) < 0.03


def test_freeze_gate_both_states():
    from lam_stage_a import freeze

    # Unset (None): never raises, regardless of the current version.
    freeze.check_not_frozen(None, "1.3.0")
    freeze.check_not_frozen(None, "9.9.9")
    # Set and matching: does not raise.
    freeze.check_not_frozen("1.3.0", "1.3.0")
    # Set and mismatched: raises, naming both versions.
    with pytest.raises(freeze.WorldFrozenError) as excinfo:
        freeze.check_not_frozen("1.2.0", "1.3.0")
    assert "1.2.0" in str(excinfo.value)
    assert "1.3.0" in str(excinfo.value)


def test_generate_refuses_to_run_when_frozen(tmp_path, monkeypatch):
    import lam_stage_a

    monkeypatch.setattr(lam_stage_a, "FROZEN_WORLD_VERSION", "0.0.1")
    monkeypatch.setattr("lam_stage_a.cli.FROZEN_WORLD_VERSION", "0.0.1")
    out_dir = tmp_path / "frozen_refused"
    with pytest.raises(Exception):
        cli.main(["generate", "--preset", "smoke", "--seed", "1", "--out", str(out_dir)])
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# v1.4 amendment, change 3: constraint distractors keyed on
# (task_class, forbidden_value), not on task_class alone.
# ---------------------------------------------------------------------------


def test_constraint_distractors_may_reuse_a_neighbour_class_with_a_different_value():
    # At density 8, the three constraint anchors need 24 distinct
    # distractors between them, sharing one used set, but only 8
    # confusable neighbour classes are declared. Keying on the pair, not
    # the class alone, is what makes this possible: the same neighbour
    # class must recur, each time with a different forbidden value.
    cell = gen.Cell(1024, 8, "constraint", "topical")
    rng = random.Random(29)
    ep = gen.generate_episode(cell, 0, rng)
    distractor_ids = set(ep.query.distractor_item_ids)
    by_id = {it.item_id: it for it in ep.items}
    distractors = [by_id[i] for i in distractor_ids]
    assert len(distractors) == 24

    pairs = [(it.payload["task_class"], it.payload["forbidden_value"]) for it in distractors]
    assert len(set(pairs)) == len(pairs), "every (task_class, forbidden_value) pair must be distinct"

    class_counts = {}
    for task_class, _ in pairs:
        class_counts[task_class] = class_counts.get(task_class, 0) + 1
    assert max(class_counts.values()) > 1, "at least one neighbour class must recur with a different value"
