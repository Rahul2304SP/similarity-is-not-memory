import copy
import random

import pytest

from lam_stage_a import generate as gen
from lam_stage_a import validate as val


def _fresh_smoke_dataset(seed=1):
    config = {
        "dataset_name": "smoke",
        "master_seed": seed,
        "horizons": [16, 64],
        "densities": [0, 2],
        "episodes_per_type_per_cell": 2,
    }
    return gen.generate_dataset(config).episodes


def test_freshly_generated_smoke_dataset_has_no_violations():
    episodes = _fresh_smoke_dataset(seed=1)
    assert len(episodes) > 0
    for ep in episodes:
        assert val.validate_episode(ep) == []


def _by_id(ep):
    return {it.item_id: it for it in ep.items}


def _find_episode(episodes, dep_type, min_distractors=0):
    for ep in episodes:
        if ep.dependency_type == dep_type and len(ep.query.distractor_item_ids) >= min_distractors:
            return copy.deepcopy(ep)
    raise AssertionError(f"no episode of type {dep_type} with >= {min_distractors} distractors")


@pytest.fixture(scope="module")
def episodes():
    return _fresh_smoke_dataset(seed=1)


def test_corrupt_sufficiency(episodes):
    ep = _find_episode(episodes, "long_range")
    ep.query.answer = ["__definitely_wrong__"]
    assert val.validate_episode(ep) == ["sufficiency"]


def _find_episode_with_chatter_filler(episodes, dep_type, density):
    # Chatter is a small share of the mix (5 to 10 percent) and can round
    # to zero at horizon 16, so search across candidates rather than
    # assume the first matching episode has one.
    for ep in episodes:
        if ep.dependency_type != dep_type or ep.density != density:
            continue
        if any(it.role == "filler" and it.payload.get("kind") == "filler" for it in ep.items):
            return copy.deepcopy(ep)
    raise AssertionError(f"no {dep_type} density {density} episode with a chatter filler item")


def test_corrupt_minimality(episodes):
    # Must corrupt a chatter kind filler item (payload kind "filler", no
    # entity or attribute), not a fact shaped one (same_entity,
    # same_attribute, unrelated). Adding a fact shaped filler's own id to
    # required_item_ids would also make filler_irrelevance's reserved key
    # set include that same item's own (entity, attribute) pair, which
    # then flags that item against itself, a second, unrelated violation
    # this test is not about.
    ep = _find_episode_with_chatter_filler(episodes, "long_range", 0)
    filler = next(it for it in ep.items if it.role == "filler" and it.payload.get("kind") == "filler")
    ep.query.required_item_ids = sorted(ep.query.required_item_ids + [filler.item_id])
    assert val.validate_episode(ep) == ["minimality"]


def test_corrupt_distractor_insufficiency(episodes):
    ep = next(e for e in episodes if e.dependency_type == "long_range" and e.density == 2)
    ep = copy.deepcopy(ep)
    by_id = _by_id(ep)
    required = by_id[ep.query.required_item_ids[0]]
    distractor_id = ep.query.distractor_item_ids[0]
    by_id[distractor_id].payload = dict(required.payload)
    assert val.validate_episode(ep) == ["distractor_insufficiency"]


def test_corrupt_harm_is_wrong(episodes):
    ep = next(e for e in episodes if e.dependency_type == "supersession" and e.density == 0)
    ep = copy.deepcopy(ep)
    by_id = _by_id(ep)
    # Every harmful item must resolve to the true answer, not just one,
    # since solve() walks all of them in position order and a chain of
    # three leaves two harmful items, the later of which would otherwise
    # still overwrite the corruption on the first.
    for harmful_id in ep.query.harmful_item_ids:
        by_id[harmful_id].payload["value"] = ep.query.answer[0]
    assert val.validate_episode(ep) == ["harm_is_wrong"]


def test_corrupt_horizon(episodes):
    ep = _find_episode(episodes, "long_range")
    ep.items[0].position = ep.items[1].position
    assert val.validate_episode(ep) == ["horizon"]


def test_corrupt_tail_filler(episodes):
    ep = _find_episode(episodes, "long_range")
    ep.items[-1].role = "required"
    assert val.validate_episode(ep) == ["tail_filler"]


def test_corrupt_answer_exclusivity(episodes):
    # v1.1 replaces the overlap check with answer_exclusivity: no item
    # outside R may contain a string from query.answer.
    ep = next(e for e in episodes if e.dependency_type == "long_range" and e.density == 0)
    ep = copy.deepcopy(ep)
    filler = next(it for it in ep.items if it.role == "filler")
    filler.text = f"By the way, someone already mentioned {ep.query.answer[0]} earlier."
    assert val.validate_episode(ep) == ["answer_exclusivity"]


def test_corrupt_indirection_isolation(episodes):
    ep = next(e for e in episodes if e.dependency_type == "indirection" and e.density == 0)
    ep = copy.deepcopy(ep)
    entity_a = ep.query.payload["entity"]
    by_id = _by_id(ep)
    required_items = [by_id[i] for i in ep.query.required_item_ids]
    fact_item = next(it for it in required_items if it.payload.get("kind") == "fact")
    fact_item.text = fact_item.text[:-1] + f", as requested by {entity_a}."
    assert val.validate_episode(ep) == ["indirection_isolation"]


def test_corrupt_filler_irrelevance_chatter_vocabulary(episodes):
    # v1.2: chatter kind filler must still be vocabulary free.
    ep = _find_episode_with_chatter_filler(episodes, "long_range", 0)
    filler = next(it for it in ep.items if it.role == "filler" and it.payload.get("kind") == "filler")
    filler.text = "The atlas service had a routine status update this morning."
    assert val.validate_episode(ep) == ["filler_irrelevance"]


def test_corrupt_filler_irrelevance_key_collision(episodes):
    # v1.2: a fact shaped filler item must never reuse an (entity,
    # attribute) key already used by R.
    ep = next(e for e in episodes if e.dependency_type == "long_range" and e.density == 0)
    ep = copy.deepcopy(ep)
    by_id = _by_id(ep)
    required = by_id[ep.query.required_item_ids[0]]
    filler = next(
        it
        for it in ep.items
        if it.role == "filler" and it.payload.get("kind") == "fact" and it.item_id != required.item_id
    )
    filler.payload["entity"] = required.payload["entity"]
    filler.payload["attribute"] = required.payload["attribute"]
    assert val.validate_episode(ep) == ["filler_irrelevance"]


def test_corrupt_no_dashes(episodes):
    ep = next(e for e in episodes if e.dependency_type == "long_range" and e.density == 0)
    ep = copy.deepcopy(ep)
    filler = next(it for it in ep.items if it.role == "filler")
    # Built with chr() so this source file never contains the literal
    # em dash character on disk.
    filler.text = "Coffee machine broke down " + chr(0x2014) + " again."
    assert val.validate_episode(ep) == ["no_dashes"]


# ---------------------------------------------------------------------------
# style_leak, v1.1 amendment change 4. Dataset level, not per episode.
# ---------------------------------------------------------------------------


def test_style_leak_within_threshold_on_fresh_smoke_dataset(episodes):
    max_f1, worst_tokens = val.compute_style_leak(episodes)
    assert max_f1 <= val.STYLE_LEAK_MAX_F1
    assert len(worst_tokens) <= 10


def test_style_leak_catches_a_deliberately_padded_dataset(episodes):
    """The check must be proven to have teeth: reintroduce the exact kind
    of shared trailing clause the v1.1 amendment removed from the
    templates, appended directly onto every planted item's text, and
    assert the check both reports a higher max F1 and raises."""
    padded = copy.deepcopy(episodes)
    clause = " confirmed during the weekly infrastructure review."
    planted_roles = ("required", "superseded", "link", "distractor")
    for ep in padded:
        for it in ep.items:
            if it.role in planted_roles:
                it.text = it.text + clause

    max_f1, worst_tokens = val.compute_style_leak(padded)
    assert max_f1 > val.STYLE_LEAK_MAX_F1
    assert worst_tokens[0]["token"] in ("weekly", "review", "infrastructure", "confirmed")
    assert worst_tokens[0]["in_background"] == 0

    with pytest.raises(val.StyleLeakError):
        val.check_style_leak(padded, raise_on_failure=True)


def test_style_leak_passes_vacuously_check(episodes):
    """A sanity check on the check itself: raise_on_failure=False never
    raises, even on the padded dataset, so callers that only want the
    number (stats) can rely on that."""
    padded = copy.deepcopy(episodes)
    clause = " confirmed during the weekly infrastructure review."
    for ep in padded:
        for it in ep.items:
            if it.role in ("required", "superseded", "link", "distractor"):
                it.text = it.text + clause
    max_f1, _ = val.check_style_leak(padded, raise_on_failure=False)
    assert max_f1 > val.STYLE_LEAK_MAX_F1


# ---------------------------------------------------------------------------
# horizon_manipulation, v1.2 amendment change 4. Dataset level, pre
# registered in the protocol.
# ---------------------------------------------------------------------------


def _horizon_sweep_dataset(seed=2, episodes_per_type_per_cell=4):
    config = {
        "dataset_name": "sweep",
        "master_seed": seed,
        "horizons": [16, 64],
        "densities": [2],
        "episodes_per_type_per_cell": episodes_per_type_per_cell,
    }
    return gen.generate_dataset(config).episodes


def test_horizon_manipulation_passes_on_a_real_sweep():
    # v1.3 amendment change 3: gated per dependency type within topical,
    # every type must independently pass, not just the pooled mean.
    episodes = _horizon_sweep_dataset()
    grouped, per_type_topical = val.check_horizon_manipulation(episodes, raise_on_failure=False)
    assert per_type_topical
    for dep, result in per_type_topical.items():
        assert result is not None, dep
        assert result["passed"], (dep, result)


def test_horizon_manipulation_fails_on_a_deliberately_inert_dataset():
    """Reconstruct the exact fault the v1.2 amendment fixes: filler that
    carries no lexical connection to the query at all, so the on topic
    count stops scaling with horizon. Every filler item's text is replaced
    with a chatter line, mirroring the v1.1 world's filler_purity rule.
    Every topical type, including constraint (whose own v1.2 gap this
    text replacement also erases, since same_task_class filler is
    overwritten too), should fail."""
    from lam_stage_a.world import FILLER_TOPICS

    episodes = _horizon_sweep_dataset()
    inert = copy.deepcopy(episodes)
    for ep in inert:
        i = 0
        for it in ep.items:
            if it.role == "filler":
                it.text = FILLER_TOPICS[i % len(FILLER_TOPICS)]
                i += 1

    grouped, per_type_topical = val.check_horizon_manipulation(inert, raise_on_failure=False)
    assert per_type_topical
    failing = [dep for dep, r in per_type_topical.items() if r is not None and not r["passed"]]
    assert failing, per_type_topical
    assert "constraint" in failing

    with pytest.raises(val.HorizonManipulationError):
        val.check_horizon_manipulation(inert, raise_on_failure=True)


def test_horizon_manipulation_isolates_constraint_when_only_its_filler_is_replaced():
    """The per type gate must name exactly the broken type, not just
    detect that something, somewhere, is broken. Only constraint's
    topical filler is replaced with chatter, every other type and mix is
    untouched, so only constraint should fail."""
    from lam_stage_a.world import FILLER_TOPICS

    episodes = _horizon_sweep_dataset()
    inert = copy.deepcopy(episodes)
    for ep in inert:
        if ep.dependency_type != "constraint" or ep.filler_mix != "topical":
            continue
        i = 0
        for it in ep.items:
            if it.role == "filler":
                it.text = FILLER_TOPICS[i % len(FILLER_TOPICS)]
                i += 1

    grouped, per_type_topical = val.check_horizon_manipulation(inert, raise_on_failure=False)
    failing = [dep for dep, r in per_type_topical.items() if r is not None and not r["passed"]]
    assert failing == ["constraint"], per_type_topical

    with pytest.raises(val.HorizonManipulationError) as excinfo:
        val.check_horizon_manipulation(inert, raise_on_failure=True)
    assert "constraint" in str(excinfo.value)
