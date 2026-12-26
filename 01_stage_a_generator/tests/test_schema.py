import json

from lam_stage_a.schema import Episode, Item, Query


def _sample_item(item_id="i0000", role="required"):
    return Item(
        item_id=item_id,
        position=0,
        role=role,
        text="The deploy window for atlas is 03:00 to 04:00 UTC.",
        payload={"kind": "fact", "entity": "atlas", "attribute": "deploy window", "value": "03:00 to 04:00 UTC"},
    )


def _sample_query():
    return Query(
        query_id="q0",
        dependency_type="long_range",
        text="What is the deploy window for atlas?",
        payload={"kind": "fact_lookup", "entity": "atlas", "attribute": "deploy window"},
        answer=["03:00 to 04:00 UTC"],
        required_item_ids=["i0000"],
        harmful_item_ids=[],
        distractor_item_ids=[],
    )


def _sample_episode():
    return Episode(
        episode_id="smoke-h16-d0-long_range-00000",
        horizon=1,
        density=0,
        seed=123,
        dependency_type="long_range",
        items=[_sample_item()],
        query=_sample_query(),
        generator_version="1.0.0",
        overlap_required_mean=None,
        overlap_distractor_mean=None,
    )


def test_item_round_trip():
    item = _sample_item()
    d = item.to_dict()
    restored = Item.from_dict(d)
    assert restored == item
    assert restored.to_dict() == d


def test_query_round_trip():
    q = _sample_query()
    d = q.to_dict()
    restored = Query.from_dict(d)
    assert restored == q
    assert restored.to_dict() == d


def test_episode_round_trip():
    ep = _sample_episode()
    d = ep.to_dict()
    restored = Episode.from_dict(d)
    assert restored.to_dict() == d
    assert restored.episode_id == ep.episode_id
    assert restored.items[0].to_dict() == ep.items[0].to_dict()
    assert restored.query.to_dict() == ep.query.to_dict()


def test_serialisation_is_byte_stable():
    ep = _sample_episode()
    s1 = json.dumps(ep.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    s2 = json.dumps(ep.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert s1 == s2

    # Field order in to_dict must not matter, since the dump is sort_keys.
    d = ep.to_dict()
    reordered = {k: d[k] for k in reversed(list(d.keys()))}
    s3 = json.dumps(reordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert s1 == s3
