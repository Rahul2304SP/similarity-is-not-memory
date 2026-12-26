"""Episode construction, section 5 of the spec, as amended by
SPEC_AMENDMENT_v1.1.md and SPEC_AMENDMENT_v1.2.md.

generate_episode(cell, index, rng) -> Episode builds one episode from a
single, already seeded random.Random instance. It never derives its own
seeds. generate_dataset(config) -> DatasetResult owns seed derivation and
the validation retry loop, because those need the cell seed and the episode
index, which generate_episode's signature does not carry.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, namedtuple

from . import validate as _validate_module
from .schema import Episode, Item, Query
from .overlap import mean_overlap
from .world import (
    ENTITIES,
    ATTRIBUTES,
    VALUE_POOLS,
    RELATIONS,
    TASK_CLASSES,
    CANDIDATE_POOLS,
    FACT_TEMPLATES,
    CORRECTION_TEMPLATES,
    LINK_TEMPLATES,
    CONSTRAINT_TEMPLATES,
    CANDIDATES_TEMPLATES,
    FACT_QUERY_TEMPLATES,
    INDIRECTION_QUERY_TEMPLATES,
    AGGREGATION_QUERY_TEMPLATES,
    CONSTRAINT_QUERY_TEMPLATES,
    NOISE_QUERY_TEMPLATES,
    NOISE_QUERY_POOL,
    FILLER_TOPICS,
    FILLER_MIX,
    FILLER_MIX_NAMES,
    CONSTRAINT_FILLER_MIX,
    SAME_TASK_CLASS_TEMPLATES,
    ALL_ENTITY_LIKE_NAMES,
    ALL_ATTRIBUTE_LIKE_NAMES,
    ATTRIBUTE_NEIGHBOUR_BASE,
    CONFUSABLE_ENTITIES,
    CONFUSABLE_ATTRIBUTES,
    CONFUSABLE_TASK_CLASSES,
    format_list,
)
from . import __version__

DEPENDENCY_TYPES = ("long_range", "supersession", "indirection", "aggregation", "constraint")

FILLER_KINDS = ("same_entity", "same_attribute", "unrelated", "chatter", "same_task_class")

Cell = namedtuple("Cell", ["horizon", "density", "dependency_type", "filler_mix"])


def cell_key(cell) -> str:
    return f"h{cell.horizon}-d{cell.density}-{cell.dependency_type}-{cell.filler_mix}"


class InfeasibleCellError(Exception):
    """Raised when the items a dependency type requires, plus distractors,
    plus the trailing filler, do not fit inside the horizon."""

    def __init__(self, horizon, density, dependency_type, planted, tail):
        self.horizon = horizon
        self.density = density
        self.dependency_type = dependency_type
        self.planted = planted
        self.tail = tail
        message = (
            f"Cell horizon={horizon}, density={density}, dependency_type="
            f"{dependency_type!r} is infeasible. Needed planted={planted} plus "
            f"tail={tail} positions, only horizon={horizon} were available."
        )
        super().__init__(message)


class DistractorExhaustionError(Exception):
    """Raised when the declared confusable neighbour sets do not have
    enough distinct options to build the requested number of non colliding
    distractors for one anchor item."""

    def __init__(self, kind, key, needed, available):
        self.kind = kind
        self.key = key
        self.needed = needed
        self.available = available
        message = (
            f"Needed {needed} distinct {kind} distractors for {key!r}, only "
            f"{available} non colliding options were available. Widen the "
            "relevant confusable neighbour set in world.py."
        )
        super().__init__(message)


class ValueExhaustionError(Exception):
    """Raised, per the v1.1 amendment, when a value pool cannot supply
    enough distinct values that are neither the source item's own value nor
    any string in the query's answer. Never silently reused."""

    def __init__(self, attribute_or_task_class, pool_size, needed):
        self.attribute_or_task_class = attribute_or_task_class
        self.pool_size = pool_size
        self.needed = needed
        message = (
            f"Needed {needed} distinct non answer values for "
            f"{attribute_or_task_class!r}, the declared pool only has "
            f"{pool_size} values total. Widen the pool in world.py."
        )
        super().__init__(message)


class FillerExhaustionError(Exception):
    """Raised, per the v1.2 amendment, when the world does not have enough
    distinct, unreserved (entity, attribute) keys left to build a composed
    filler item. Never silently reused, never silently skipped."""

    def __init__(self, kind, key, needed, available):
        self.kind = kind
        self.key = key
        self.needed = needed
        self.available = available
        message = (
            f"Could not build a {kind!r} filler item for {key!r}, needed "
            f"{needed}, {available} non colliding options were available. "
            "Widen the world's vocabulary in world.py."
        )
        super().__init__(message)


ValidityError = _validate_module.ValidityError


# ---------------------------------------------------------------------------
# Seed derivation. filler_mix joins the cell seed as a fourth factor, per
# the v1.2 amendment, change 2.
# ---------------------------------------------------------------------------


def _seed_from_string(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def cell_seed(master_seed, horizon, density, dependency_type, filler_mix) -> int:
    return _seed_from_string(f"{master_seed}|{horizon}|{density}|{dependency_type}|{filler_mix}")


def episode_seed(cell_seed_value, index, retry) -> int:
    return _seed_from_string(f"{cell_seed_value}|{index}|{retry}")


# ---------------------------------------------------------------------------
# Internal planted-item stub, before ids and positions are assigned.
# ---------------------------------------------------------------------------


class _Stub:
    __slots__ = ("role", "payload", "text", "template")

    def __init__(self, role, payload, text, template):
        self.role = role
        self.payload = payload
        self.text = text
        self.template = template


PlantResult = namedtuple(
    "PlantResult", ["anchors", "order_groups", "R", "H", "query_text", "query_payload", "answer"]
)


def _plant_long_range(rng):
    entity = rng.choice(ENTITIES)
    attribute = rng.choice(ATTRIBUTES)
    value = rng.choice(VALUE_POOLS[attribute])
    template = rng.choice(FACT_TEMPLATES)
    text = template.format(entity=entity, attribute=attribute, value=value)
    stub = _Stub("required", {"kind": "fact", "entity": entity, "attribute": attribute, "value": value}, text, template)
    query_text = rng.choice(FACT_QUERY_TEMPLATES).format(entity=entity, attribute=attribute)
    query_payload = {"kind": "fact_lookup", "entity": entity, "attribute": attribute}
    return PlantResult([stub], [], [stub], [], query_text, query_payload, [value])


def _plant_supersession(rng):
    entity = rng.choice(ENTITIES)
    attribute = rng.choice(ATTRIBUTES)
    chain_len = rng.choice([2, 3])
    values = rng.sample(VALUE_POOLS[attribute], chain_len)
    stubs = []
    for i, value in enumerate(values):
        template = rng.choice(FACT_TEMPLATES) if i == 0 else rng.choice(CORRECTION_TEMPLATES)
        text = template.format(entity=entity, attribute=attribute, value=value)
        role = "required" if i == chain_len - 1 else "superseded"
        stubs.append(_Stub(role, {"kind": "fact", "entity": entity, "attribute": attribute, "value": value}, text, template))
    R = [stubs[-1]]
    H = stubs[:-1]
    query_text = rng.choice(FACT_QUERY_TEMPLATES).format(entity=entity, attribute=attribute)
    query_payload = {"kind": "fact_lookup", "entity": entity, "attribute": attribute}
    order_groups = [("order", stubs)]
    return PlantResult(stubs, order_groups, R, H, query_text, query_payload, [values[-1]])


def _plant_indirection(rng):
    entity_a = rng.choice(ENTITIES)
    entity_b = rng.choice([e for e in ENTITIES if e != entity_a])
    relation = rng.choice(RELATIONS)
    attribute = rng.choice(ATTRIBUTES)
    value = rng.choice(VALUE_POOLS[attribute])
    link_template = rng.choice(LINK_TEMPLATES)
    link_text = link_template.format(entity=entity_a, relation=relation, target=entity_b)
    link_stub = _Stub("link", {"kind": "link", "entity": entity_a, "relation": relation, "target": entity_b}, link_text, link_template)
    fact_template = rng.choice(FACT_TEMPLATES)
    fact_text = fact_template.format(entity=entity_b, attribute=attribute, value=value)
    fact_stub = _Stub("required", {"kind": "fact", "entity": entity_b, "attribute": attribute, "value": value}, fact_text, fact_template)
    anchors = [link_stub, fact_stub]
    query_text = rng.choice(INDIRECTION_QUERY_TEMPLATES).format(entity=entity_a, relation=relation, attribute=attribute)
    query_payload = {"kind": "indirect_lookup", "entity": entity_a, "relation": relation, "attribute": attribute}
    return PlantResult(anchors, [], anchors, [], query_text, query_payload, [value])


def _plant_aggregation(rng):
    n = rng.choice([2, 3, 4])
    attribute = rng.choice(ATTRIBUTES)
    entities = rng.sample(ENTITIES, n)
    stubs = []
    values = []
    for entity in entities:
        value = rng.choice(VALUE_POOLS[attribute])
        template = rng.choice(FACT_TEMPLATES)
        text = template.format(entity=entity, attribute=attribute, value=value)
        stubs.append(_Stub("required", {"kind": "fact", "entity": entity, "attribute": attribute, "value": value}, text, template))
        values.append(value)
    query_text = rng.choice(AGGREGATION_QUERY_TEMPLATES).format(attribute=attribute, entity_list=format_list(entities))
    query_payload = {"kind": "aggregate_lookup", "entities": list(entities), "attribute": attribute}
    return PlantResult(stubs, [], stubs, [], query_text, query_payload, values)


def _plant_constraint(rng):
    """v1.1: R is four items, one candidates item listing four values, and
    three constraint items, each forbidding a different one of those four,
    so exactly one candidate survives. All three constraint items must
    precede the candidates item in position order, but have no required
    order among themselves, hence the "precede_one" order group below
    rather than a strict chain."""
    task_class = rng.choice(TASK_CLASSES)
    pool = CANDIDATE_POOLS[task_class]
    candidates = rng.sample(pool, 4)
    allowed = rng.choice(candidates)
    forbidden_values = [v for v in candidates if v != allowed]

    constraint_stubs = []
    for fv in forbidden_values:
        template = rng.choice(CONSTRAINT_TEMPLATES)
        text = template.format(task_class=task_class, value=fv)
        constraint_stubs.append(
            _Stub("required", {"kind": "constraint", "task_class": task_class, "forbidden_value": fv}, text, template)
        )

    display_values = list(candidates)
    rng.shuffle(display_values)
    candidates_template = rng.choice(CANDIDATES_TEMPLATES)
    candidates_text = candidates_template.format(task_class=task_class, value_list=format_list(display_values))
    candidates_stub = _Stub(
        "required", {"kind": "candidates", "task_class": task_class, "values": display_values}, candidates_text, candidates_template
    )

    anchors = constraint_stubs + [candidates_stub]
    R = anchors
    order_groups = [("precede_one", constraint_stubs, candidates_stub)]
    query_text = rng.choice(CONSTRAINT_QUERY_TEMPLATES).format(task_class=task_class)
    query_payload = {"kind": "constraint_lookup", "task_class": task_class}
    return PlantResult(anchors, order_groups, R, [], query_text, query_payload, [allowed])


_PLANTERS = {
    "long_range": _plant_long_range,
    "supersession": _plant_supersession,
    "indirection": _plant_indirection,
    "aggregation": _plant_aggregation,
    "constraint": _plant_constraint,
}


# ---------------------------------------------------------------------------
# Distractors, one rule for all five types (v1.1 amendment, change 5).
#
# A distractor is built from exactly one source item in R by:
#   1. perturbing exactly one identifying field to a declared confusable
#      neighbour (entity or attribute for a fact, entity or target for a
#      link, task_class for a constraint), and
#   2. for facts and constraints, drawing a different value from the
#      appropriate pool, excluding the source item's own value and every
#      string in query.answer. Links have no value field, so step 2 does
#      not apply to them.
# ---------------------------------------------------------------------------


def _fact_distractors(anchor, n, rng, used_pairs, exclude_values):
    entity = anchor.payload["entity"]
    attribute = anchor.payload["attribute"]
    source_value = anchor.payload["value"]

    field_options = []
    for neigh in CONFUSABLE_ENTITIES[entity]:
        field_options.append((neigh, attribute))
    for neigh in CONFUSABLE_ATTRIBUTES[attribute]:
        field_options.append((entity, neigh))
    rng.shuffle(field_options)

    chosen_fields = []
    for opt in field_options:
        if opt in used_pairs:
            continue
        chosen_fields.append(opt)
        used_pairs.add(opt)
        if len(chosen_fields) == n:
            break
    if len(chosen_fields) < n:
        raise DistractorExhaustionError("fact", (entity, attribute), n, len(field_options))

    excluded = set(exclude_values) | {source_value}
    value_pool = [v for v in VALUE_POOLS[attribute] if v not in excluded]
    if len(value_pool) < n:
        raise ValueExhaustionError(attribute, len(VALUE_POOLS[attribute]), n)
    chosen_values = rng.sample(value_pool, n)

    stubs = []
    for (e, a), v in zip(chosen_fields, chosen_values):
        text = anchor.template.format(entity=e, attribute=a, value=v)
        stubs.append(_Stub("distractor", {"kind": "fact", "entity": e, "attribute": a, "value": v}, text, anchor.template))
    return stubs


def _link_distractors(anchor, n, rng, used_link_keys):
    # Links carry no value field, so only the identifying field is
    # perturbed, per the amendment's restated rule.
    entity = anchor.payload["entity"]
    relation = anchor.payload["relation"]
    target = anchor.payload["target"]
    options = []
    for neigh in CONFUSABLE_ENTITIES[entity]:
        options.append((neigh, target))
    for neigh in CONFUSABLE_ENTITIES[target]:
        options.append((entity, neigh))
    rng.shuffle(options)
    chosen = []
    for e, t in options:
        key = (e, relation, t)
        if key in used_link_keys:
            continue
        chosen.append((e, t))
        used_link_keys.add(key)
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise DistractorExhaustionError("link", (entity, relation, target), n, len(options))
    stubs = []
    for e, t in chosen:
        text = anchor.template.format(entity=e, relation=relation, target=t)
        stubs.append(_Stub("distractor", {"kind": "link", "entity": e, "relation": relation, "target": t}, text, anchor.template))
    return stubs


def _constraint_distractors(anchor, n, rng, used_task_class_pairs, exclude_values):
    """v1.4 amendment, change 3: keyed on (task_class, forbidden_value),
    not on task_class alone. Confusable neighbour task class labels are
    kept on their merits per the v1.1 amendment's change 7, a near miss
    class name is a more genuine distractor than an unrelated one.
    Keying on the class alone needs 3 * density distinct neighbour
    classes per constraint episode, since the three constraint anchors
    share one used set, which the 8 declared neighbours cannot support
    at density 8. Keying on the pair lets the same neighbour class recur
    with a different forbidden value, exactly as R itself already does
    with three constraint items on one real class with different
    forbidden values."""
    task_class = anchor.payload["task_class"]
    source_value = anchor.payload["forbidden_value"]
    neighbours = CONFUSABLE_TASK_CLASSES[task_class]

    excluded = set(exclude_values) | {source_value}
    value_pool = [v for v in CANDIDATE_POOLS[task_class] if v not in excluded]
    if not value_pool:
        raise ValueExhaustionError(task_class, len(CANDIDATE_POOLS[task_class]), 1)

    options = [(c, v) for c in neighbours for v in value_pool]
    rng.shuffle(options)
    chosen = []
    for opt in options:
        if opt in used_task_class_pairs:
            continue
        chosen.append(opt)
        used_task_class_pairs.add(opt)
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise DistractorExhaustionError("constraint", task_class, n, len(options))

    stubs = []
    for c, v in chosen:
        template = rng.choice(CONSTRAINT_TEMPLATES)
        text = template.format(task_class=c, value=v)
        stubs.append(_Stub("distractor", {"kind": "constraint", "task_class": c, "forbidden_value": v}, text, template))
    return stubs


def _build_distractors(anchors, R, density, rng, answer):
    """One rule for all five types: density distractors for every item in
    R whose payload kind is fact, link or constraint. The candidates item
    never generates distractors. Returns (distractors, used_pairs,
    used_link_keys), the used_pairs set is also what filler construction
    must avoid, since it already covers every (entity, attribute) key in
    R, H and the distractor set."""
    used_pairs = set()
    used_link_keys = set()
    used_task_class_pairs = set()
    for stub in anchors:
        p = stub.payload
        if p.get("kind") == "fact":
            used_pairs.add((p["entity"], p["attribute"]))
        elif p.get("kind") == "link":
            used_link_keys.add((p["entity"], p["relation"], p["target"]))
        elif p.get("kind") == "constraint":
            used_task_class_pairs.add((p["task_class"], p["forbidden_value"]))

    if density == 0:
        return [], used_pairs, used_link_keys

    exclude_values = set(answer)

    distractors = []
    for stub in R:
        kind = stub.payload.get("kind")
        if kind == "fact":
            distractors.extend(_fact_distractors(stub, density, rng, used_pairs, exclude_values))
        elif kind == "link":
            distractors.extend(_link_distractors(stub, density, rng, used_link_keys))
        elif kind == "constraint":
            distractors.extend(_constraint_distractors(stub, density, rng, used_task_class_pairs, exclude_values))
        # kind == "candidates": no distractors, per the amendment.
    return distractors, used_pairs, used_link_keys


# ---------------------------------------------------------------------------
# v1.2 amendment, change 1: filler is composed, not sampled. Four kinds:
# same_entity, same_attribute, unrelated (all fact shaped, role filler),
# and chatter (the office noise lines, role filler).
# ---------------------------------------------------------------------------


def _query_entities_and_attribute(query_payload):
    """Return (entities, attribute) as understood by the query text itself,
    used to build same_entity and same_attribute filler. constraint has
    neither, its query names a task_class, not an entity or attribute."""
    kind = query_payload.get("kind")
    if kind in ("fact_lookup", "indirect_lookup"):
        return [query_payload["entity"]], query_payload["attribute"]
    if kind == "aggregate_lookup":
        return list(query_payload["entities"]), query_payload["attribute"]
    if kind == "constraint_lookup":
        return [], None
    raise ValueError(f"unrecognised query payload kind {kind!r}")


def _filler_pools(anchors):
    """Entity like and attribute like name pools available to filler,
    excluding the real entities and attributes touched by R or H, and
    excluding their confusable neighbours, which are reserved for
    distractors. Both pools include confusable neighbour strings of
    everything else in the world, per change 1's explicit sourcing rule,
    which is what keeps a 1024 item history from running out of distinct
    (entity, attribute) keys, see BUILD_REPORT.md, "v1.2 amendment"."""
    reserved_entities = set()
    reserved_attributes = set()
    for stub in anchors:
        p = stub.payload
        if p.get("kind") == "fact":
            reserved_entities.add(p["entity"])
            reserved_attributes.add(p["attribute"])
        elif p.get("kind") == "link":
            reserved_entities.add(p["entity"])
            reserved_entities.add(p["target"])

    reserved_entity_neighbours = set()
    for e in reserved_entities:
        reserved_entity_neighbours.update(CONFUSABLE_ENTITIES[e])
    reserved_attribute_neighbours = set()
    for a in reserved_attributes:
        reserved_attribute_neighbours.update(CONFUSABLE_ATTRIBUTES[a])

    entity_pool = [
        n for n in ALL_ENTITY_LIKE_NAMES if n not in reserved_entities and n not in reserved_entity_neighbours
    ]
    attribute_pool = [
        n for n in ALL_ATTRIBUTE_LIKE_NAMES if n not in reserved_attributes and n not in reserved_attribute_neighbours
    ]
    return entity_pool, attribute_pool


_FILLER_FACT_MAX_ATTEMPTS = 500


def _build_filler_fact(kind, query_entities, query_attribute, entity_pool, attribute_pool, reserved_pairs, exclude_values, used_texts, rng):
    """Build one fact shaped filler item of the given kind. reserved_pairs
    is the fixed set of (entity, attribute) keys touched by R, H or the
    distractor set, which filler must never reuse, per change 1. That is
    the only exclusion on the (entity, attribute) key itself: filler items
    are otherwise free to reuse a key with a different value or template,
    text level distinctness is enforced separately, against used_texts,
    which is change 3's "seen set", not a second, stricter identifying key
    rule. An earlier draft also excluded reused keys between filler items,
    which exhausts the available (entity, attribute) space at horizon
    1024 long before the requested filler count is reached, see
    BUILD_REPORT.md, "v1.2 amendment"."""
    for _ in range(_FILLER_FACT_MAX_ATTEMPTS):
        if kind == "same_entity":
            entity = rng.choice(query_entities)
            attribute = rng.choice(attribute_pool)
        elif kind == "same_attribute":
            entity = rng.choice(entity_pool)
            attribute = query_attribute
        elif kind == "unrelated":
            entity = rng.choice(entity_pool)
            attribute = rng.choice(attribute_pool)
        else:
            raise ValueError(f"unsupported kind for _build_filler_fact: {kind!r}")

        if (entity, attribute) in reserved_pairs:
            continue
        base_attribute = ATTRIBUTE_NEIGHBOUR_BASE.get(attribute, attribute)
        value_choices = [v for v in VALUE_POOLS[base_attribute] if v not in exclude_values]
        if not value_choices:
            continue
        value = rng.choice(value_choices)
        template = rng.choice(FACT_TEMPLATES)
        text = template.format(entity=entity, attribute=attribute, value=value)
        if text in used_texts:
            continue
        used_texts.add(text)
        payload = {"kind": "fact", "entity": entity, "attribute": attribute, "value": value, "filler_kind": kind}
        return _Stub("filler", payload, text, template)

    raise FillerExhaustionError(kind, (query_attribute if kind == "same_attribute" else None), 1, 0)


def _build_same_task_class_filler(task_class, rng, used_texts):
    """v1.3 amendment, change 1. Names the query's exact task class, never
    a confusable neighbour (those are reserved for distractors), and must
    never contain any value from that task class's candidate pool, which
    is stricter than answer exclusivity because it must hold regardless of
    which query the episode actually asks. The templates have no {value}
    slot at all, so this holds by construction, the substring check below
    is a defensive second line, not the only line."""
    forbidden_substrings = [v.lower() for v in CANDIDATE_POOLS[task_class]]
    for _ in range(_FILLER_FACT_MAX_ATTEMPTS):
        entity = rng.choice(ALL_ENTITY_LIKE_NAMES)
        template = rng.choice(SAME_TASK_CLASS_TEMPLATES)
        text = template.format(task_class=task_class, entity=entity)
        text_lower = text.lower()
        if any(v and v in text_lower for v in forbidden_substrings):
            continue
        if text in used_texts:
            continue
        used_texts.add(text)
        payload = {"kind": "filler", "subkind": "same_task_class", "task_class": task_class, "entity": entity}
        return _Stub("filler", payload, text, template)

    raise FillerExhaustionError("same_task_class", task_class, 1, 0)


def _plan_filler_counts(total_filler_count, filler_mix_name, dependency_type):
    """Apply FILLER_MIX proportions to total_filler_count, rounding down
    and sending the remainder to unrelated, per change 2 of v1.1 and v1.2.
    For constraint, per v1.3 amendment change 2, there is no query entity
    or attribute for same_entity or same_attribute to be built from, so
    CONSTRAINT_FILLER_MIX is used instead, with same_task_class in their
    place, not a same_entity/same_attribute fallback redirected to
    unrelated the way v1.2 did before this kind existed."""
    if dependency_type == "constraint":
        mix = CONSTRAINT_FILLER_MIX[filler_mix_name]
        raw = {k: total_filler_count * p for k, p in mix.items()}
        counts = {k: int(v) for k, v in raw.items()}
        remainder = total_filler_count - sum(counts.values())
        counts["unrelated"] += remainder
        return {
            "same_entity": 0,
            "same_attribute": 0,
            "same_task_class": counts["same_task_class"],
            "unrelated": counts["unrelated"],
            "chatter": counts["chatter"],
        }

    mix = FILLER_MIX[filler_mix_name]
    raw = {k: total_filler_count * p for k, p in mix.items()}
    counts = {k: int(v) for k, v in raw.items()}
    remainder = total_filler_count - sum(counts.values())
    counts["unrelated"] += remainder
    counts["same_task_class"] = 0
    return counts


# ---------------------------------------------------------------------------
# Feasibility, using worst case anchor counts, used by generate_dataset to
# decide whether to attempt a cell at all. The dependency type's own random
# draw, for example aggregation's n or supersession's chain length, can only
# ever be smaller than or equal to this worst case, so a cell approved here
# is approved for every episode inside it. Promoted from a build judgement
# call to specified behaviour by the v1.1 amendment, change 7. filler_mix
# does not affect feasibility, it only changes which kind of filler is
# built, never how many filler items there are.
# ---------------------------------------------------------------------------

_WORST_CASE_ANCHORS = {
    "long_range": 1,
    "supersession": 3,
    "indirection": 2,
    "aggregation": 4,
    "constraint": 4,
}

# How many of the worst case anchors are fact, link or constraint items in
# R, which is what the single distractor count rule multiplies density by.
_WORST_CASE_DISTRACTOR_MULTIPLIER = {
    "long_range": 1,
    "supersession": 1,
    "indirection": 2,
    "aggregation": 4,
    "constraint": 3,
}


def _worst_case_planted(density, dependency_type):
    anchors = _WORST_CASE_ANCHORS[dependency_type]
    distractors = density * _WORST_CASE_DISTRACTOR_MULTIPLIER[dependency_type]
    return anchors + distractors


def is_cell_feasible(horizon, density, dependency_type):
    """Return (feasible, worst_case_planted, tail)."""
    tail = max(3, math.ceil(0.2 * horizon))
    planted = _worst_case_planted(density, dependency_type)
    return planted + tail <= horizon, planted, tail


# ---------------------------------------------------------------------------
# Ordering and placement, shuffle then resort, promoted to specified
# behaviour by the v1.1 amendment, change 7.
# ---------------------------------------------------------------------------


def _order_with_constraints(all_stubs, order_groups, rng):
    """Return a uniformly random permutation of all_stubs subject to the
    relative order required by each group in order_groups. Two kinds of
    group:

    ("order", [stub1, stub2, ...]) : a strict total order, stub1 before
    stub2 before stub3, used for the supersession chain.

    ("precede_one", [preceder1, preceder2, ...], follower) : every
    preceder must come before follower, with no required order among the
    preceders themselves, used for the three constraint items that must
    all precede the one candidates item.

    Both are implemented the same way: shuffle everything freely first,
    then, for each group, take the slots its members landed on and
    reassign the members back into those same slots in the required
    order. For "order" that order is the group's own list order. For
    "precede_one" the follower is forced onto the numerically last of
    those slots, and the preceders keep whatever relative order they
    already had after the free shuffle, among themselves, which is
    uniformly random over their k! arrangements because the initial
    shuffle is uniform. This gives a uniform distribution over every
    order-respecting arrangement, not just an arrangement that happens to
    satisfy the order, which is what keeps position from correlating with
    role beyond what the dependency type actually requires."""
    shuffled = list(all_stubs)
    rng.shuffle(shuffled)
    for group in order_groups:
        kind = group[0]
        if kind == "order":
            members = group[1]
            idxs = sorted(shuffled.index(member) for member in members)
            for slot, member in zip(idxs, members):
                shuffled[slot] = member
        elif kind == "precede_one":
            preceders, follower = group[1], group[2]
            all_members = preceders + [follower]
            idxs = sorted(shuffled.index(member) for member in all_members)
            preceders_by_current_slot = sorted(preceders, key=lambda member: shuffled.index(member))
            for slot, member in zip(idxs[:-1], preceders_by_current_slot):
                shuffled[slot] = member
            shuffled[idxs[-1]] = follower
        else:
            raise ValueError(f"unknown order group kind {kind!r}")
    return shuffled


def generate_episode(cell, index, rng):
    """Build one episode from an already seeded random.Random. Raises
    InfeasibleCellError if this specific episode's planted items, at this
    horizon and density, do not fit. Does not validate or retry, that is
    generate_dataset's job, because retrying needs a fresh derived seed
    which this function is not given."""
    plant = _PLANTERS[cell.dependency_type](rng)

    # Check feasibility with a cheap count before attempting the actual,
    # fallible distractor construction (which draws from confusable
    # neighbour and value pools and can raise DistractorExhaustionError or
    # ValueExhaustionError). An infeasible cell should report as
    # infeasible, not as a pool exhaustion error that happens to fire
    # first because it was attempted first.
    r_multiplier = sum(1 for s in plant.R if s.payload.get("kind") in ("fact", "link", "constraint"))
    planted = len(plant.anchors) + cell.density * r_multiplier
    tail = max(3, math.ceil(0.2 * cell.horizon))
    if planted + tail > cell.horizon:
        raise InfeasibleCellError(cell.horizon, cell.density, cell.dependency_type, planted, tail)

    distractors, used_pairs, used_link_keys = _build_distractors(plant.anchors, plant.R, cell.density, rng, plant.answer)
    planted_stubs = list(plant.anchors) + distractors
    assert len(planted_stubs) == planted, "distractor count must match the multiplier used for feasibility"

    ordered_planted = _order_with_constraints(planted_stubs, plant.order_groups, rng)
    available = cell.horizon - tail
    positions = sorted(rng.sample(range(available), planted))
    position_to_stub = dict(zip(positions, ordered_planted))

    remaining_positions = [p for p in range(available) if p not in position_to_stub]

    # used_texts is change 3's "seen set": every filler and noise text ever
    # placed in this episode is registered here, so construction can check
    # before accepting a draw, rather than discovering a duplicate by
    # retrying the whole episode.
    used_texts = set()

    # --- Noise queries: capped by both available room and pool size for
    # uniqueness, v1.2 amendment change 3. Overflow becomes filler.
    noise_target = round(0.1 * cell.horizon)
    noise_room_capped = min(noise_target, len(remaining_positions))
    noise_count = min(noise_room_capped, len(NOISE_QUERY_POOL))
    noise_overflow_to_filler = noise_room_capped - noise_count
    noise_positions = set(rng.sample(remaining_positions, noise_count)) if noise_count else set()
    noise_pairs = rng.sample(NOISE_QUERY_POOL, noise_count) if noise_count else []
    noise_stub_specs = []
    for question, answer in noise_pairs:
        template = rng.choice(NOISE_QUERY_TEMPLATES)
        text = template.format(question=question.capitalize() + "?", answer=answer)
        used_texts.add(text)
        noise_stub_specs.append((question, answer, text, template))

    exclude_values = set(plant.answer)

    # --- Filler, composed per FILLER_MIX, v1.2 amendment changes 1 and 2.
    # reserved_pairs (the used_pairs set from distractor construction, R, H
    # and the distractor set) is the only (entity, attribute) exclusion
    # filler observes, per change 1. Filler items are free to reuse a key
    # amongst themselves with a different value or template, text level
    # distinctness against used_texts is what change 3 actually asks for.
    reserved_pairs = used_pairs
    total_filler_count = cell.horizon - planted - noise_count
    query_entities, query_attribute = _query_entities_and_attribute(plant.query_payload)
    filler_counts = _plan_filler_counts(total_filler_count, cell.filler_mix, cell.dependency_type)

    chatter_target = filler_counts["chatter"]
    chatter_achieved = min(chatter_target, len(FILLER_TOPICS))
    chatter_overflow = chatter_target - chatter_achieved
    same_entity_target = filler_counts["same_entity"]
    same_attribute_target = filler_counts["same_attribute"]
    same_task_class_target = filler_counts["same_task_class"]
    unrelated_target = filler_counts["unrelated"]
    # Chatter overflow is explicitly redirected to unrelated, per change 3.
    # Noise overflow is not double counted here: total_filler_count is
    # already computed from the final, post cap noise_count, so any noise
    # slots that overflowed into filler are already part of
    # total_filler_count, and the mix above already spread them across all
    # kinds. noise_overflow_to_filler is recorded in fill_plan purely for
    # provenance, not added again here.
    unrelated_achieved = unrelated_target + chatter_overflow

    entity_pool, attribute_pool = _filler_pools(plant.anchors)

    filler_stubs = []
    chatter_topics = rng.sample(FILLER_TOPICS, chatter_achieved) if chatter_achieved else []
    for topic in chatter_topics:
        used_texts.add(topic)
        filler_stubs.append(_Stub("filler", {"kind": "filler", "topic": topic, "filler_kind": "chatter"}, topic, None))

    for kind, count in (
        ("same_entity", same_entity_target),
        ("same_attribute", same_attribute_target),
        ("unrelated", unrelated_achieved),
    ):
        for _ in range(count):
            filler_stubs.append(
                _build_filler_fact(
                    kind, query_entities, query_attribute, entity_pool, attribute_pool, reserved_pairs, exclude_values, used_texts, rng
                )
            )

    # v1.3 amendment, change 1: same_task_class filler, constraint only.
    task_class = plant.query_payload.get("task_class")
    for _ in range(same_task_class_target):
        filler_stubs.append(_build_same_task_class_filler(task_class, rng, used_texts))

    assert len(filler_stubs) == total_filler_count, "filler stub count must match the planned total"
    rng.shuffle(filler_stubs)

    fill_plan = {
        "same_entity_target": same_entity_target,
        "same_entity_achieved": same_entity_target,
        "same_attribute_target": same_attribute_target,
        "same_attribute_achieved": same_attribute_target,
        "same_task_class_target": same_task_class_target,
        "same_task_class_achieved": same_task_class_target,
        "unrelated_target": unrelated_target,
        "unrelated_achieved": unrelated_achieved,
        "chatter_target": chatter_target,
        "chatter_achieved": chatter_achieved,
        "chatter_overflow": chatter_overflow,
        "noise_target": noise_room_capped,
        "noise_achieved": noise_count,
        "noise_overflow": noise_overflow_to_filler,
    }

    final_stubs = [None] * cell.horizon
    for pos, stub in position_to_stub.items():
        final_stubs[pos] = stub
    noise_iter = iter(noise_stub_specs)
    filler_iter = iter(filler_stubs)
    for pos in range(cell.horizon):
        if final_stubs[pos] is not None:
            continue
        if pos in noise_positions:
            question, answer, text, template = next(noise_iter)
            final_stubs[pos] = _Stub("noise_query", {"kind": "noise_query", "question": question, "answer": answer}, text, template)
        else:
            final_stubs[pos] = next(filler_iter)

    items = []
    stub_id_by_identity = {}
    for pos, stub in enumerate(final_stubs):
        item_id = f"i{pos:04d}"
        stub_id_by_identity[id(stub)] = item_id
        items.append(Item(item_id=item_id, position=pos, role=stub.role, text=stub.text, payload=stub.payload))

    required_ids = sorted(stub_id_by_identity[id(s)] for s in plant.R)
    harmful_ids = sorted(stub_id_by_identity[id(s)] for s in plant.H)
    distractor_ids = sorted(stub_id_by_identity[id(s)] for s in distractors)

    query = Query(
        query_id="q0",
        dependency_type=cell.dependency_type,
        text=plant.query_text,
        payload=plant.query_payload,
        answer=list(plant.answer),
        required_item_ids=required_ids,
        harmful_item_ids=harmful_ids,
        distractor_item_ids=distractor_ids,
    )

    ep = Episode(
        episode_id="",
        horizon=cell.horizon,
        density=cell.density,
        seed=0,
        dependency_type=cell.dependency_type,
        filler_mix=cell.filler_mix,
        items=items,
        query=query,
        generator_version=__version__,
        fill_plan=fill_plan,
    )

    by_id = {it.item_id: it for it in items}
    req_texts = [by_id[i].text for i in required_ids]
    filler_texts = [it.text for it in items if it.role == "filler"]
    ep.overlap_required_mean = mean_overlap(query.text, req_texts)
    ep.overlap_filler_mean = mean_overlap(query.text, filler_texts) if filler_texts else None
    if distractor_ids:
        dist_texts = [by_id[i].text for i in distractor_ids]
        ep.overlap_distractor_mean = mean_overlap(query.text, dist_texts)
    return ep


# ---------------------------------------------------------------------------
# Dataset generation, seed derivation and the validation retry loop.
# ---------------------------------------------------------------------------

DatasetResult = namedtuple("DatasetResult", ["episodes", "manifest"])

MAX_RETRIES = 20


def _generate_validated_episode(cell, index, cseed):
    last_violations = None
    for retry in range(MAX_RETRIES + 1):
        eseed = episode_seed(cseed, index, retry)
        erng = random.Random(eseed)
        ep = generate_episode(cell, index, erng)
        violations = _validate_module.validate_episode(ep)
        if not violations:
            ep.seed = eseed
            return ep, retry
        last_violations = violations
    raise ValidityError(last_violations)


def serialise_episode(ep: Episode) -> str:
    return json.dumps(ep.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def generate_dataset(config: dict) -> DatasetResult:
    dataset_name = config["dataset_name"]
    master_seed = config["master_seed"]
    horizons = config["horizons"]
    densities = config["densities"]
    dependency_types = config.get("dependency_types", list(DEPENDENCY_TYPES))
    filler_mixes = config.get("filler_mixes", list(FILLER_MIX_NAMES))
    episodes_per_type_per_cell = config["episodes_per_type_per_cell"]

    episodes = []
    infeasible_cells = []
    cell_episode_counts = {}
    total_retries = 0

    for horizon in horizons:
        for density in densities:
            for dependency_type in dependency_types:
                for filler_mix in filler_mixes:
                    cell = Cell(horizon, density, dependency_type, filler_mix)
                    key = cell_key(cell)
                    feasible, worst_planted, tail = is_cell_feasible(horizon, density, dependency_type)
                    if not feasible:
                        infeasible_cells.append(
                            {
                                "cell": key,
                                "horizon": horizon,
                                "density": density,
                                "dependency_type": dependency_type,
                                "filler_mix": filler_mix,
                                "reason": (
                                    f"worst case planted={worst_planted} plus tail={tail} "
                                    f"exceeds horizon={horizon}."
                                ),
                            }
                        )
                        continue
                    cseed = cell_seed(master_seed, horizon, density, dependency_type, filler_mix)
                    count = 0
                    for index in range(episodes_per_type_per_cell):
                        ep, retries_used = _generate_validated_episode(cell, index, cseed)
                        ep.episode_id = f"{dataset_name}-{key}-{index:05d}"
                        total_retries += retries_used
                        episodes.append(ep)
                        count += 1
                    cell_episode_counts[key] = count

    manifest = _build_manifest(master_seed, config, cell_episode_counts, infeasible_cells, total_retries, episodes)
    return DatasetResult(episodes, manifest)


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _build_manifest(master_seed, config, cell_episode_counts, infeasible_cells, total_retries, episodes):
    item_char_lens = []
    item_token_lens = []
    query_char_lens = []
    query_token_lens = []
    noise_counts = []

    # Per dependency type overlap breakdown, required by v1.1 change 1.
    by_type = {dep: {"required": [], "distractor": [], "filler": []} for dep in DEPENDENCY_TYPES}
    pooled = {"required": [], "distractor": [], "filler": []}

    # Filler fill plan aggregation, v1.2 amendment changes 2 and 3.
    fill_plan_totals = Counter()

    for ep in episodes:
        for it in ep.items:
            item_char_lens.append(len(it.text))
            item_token_lens.append(len(it.text.split()))
        query_char_lens.append(len(ep.query.text))
        query_token_lens.append(len(ep.query.text.split()))
        noise_counts.append(sum(1 for it in ep.items if it.role == "noise_query"))

        if ep.fill_plan:
            for k, v in ep.fill_plan.items():
                fill_plan_totals[k] += v

        bucket = by_type[ep.dependency_type]
        bucket["required"].append(ep.overlap_required_mean)
        pooled["required"].append(ep.overlap_required_mean)
        if ep.overlap_distractor_mean is not None:
            bucket["distractor"].append(ep.overlap_distractor_mean)
            pooled["distractor"].append(ep.overlap_distractor_mean)
        if ep.overlap_filler_mean is not None:
            bucket["filler"].append(ep.overlap_filler_mean)
            pooled["filler"].append(ep.overlap_filler_mean)

    def _type_summary(bucket):
        return {
            "mean_required": _mean(bucket["required"]),
            "mean_distractor": _mean(bucket["distractor"]),
            "mean_filler": _mean(bucket["filler"]),
            "n_episodes": len(bucket["required"]),
            "n_episodes_with_distractors": len(bucket["distractor"]),
        }

    overlap_by_type = {dep: _type_summary(by_type[dep]) for dep in DEPENDENCY_TYPES}
    overlap_pooled = _type_summary(pooled)

    return {
        "generator_version": __version__,
        "master_seed": master_seed,
        "config": config,
        "cell_episode_counts": cell_episode_counts,
        "infeasible_cells": infeasible_cells,
        "total_retries": total_retries,
        "overlap_stats": {
            "pooled": overlap_pooled,
            "by_dependency_type": overlap_by_type,
        },
        "mean_lengths": {
            "item_chars_mean": _mean(item_char_lens),
            "item_tokens_mean": _mean(item_token_lens),
            "query_chars_mean": _mean(query_char_lens),
            "query_tokens_mean": _mean(query_token_lens),
        },
        "noise_query_stats": {
            "mean": _mean(noise_counts),
            "min": min(noise_counts) if noise_counts else None,
            "max": max(noise_counts) if noise_counts else None,
        },
        "fill_plan_totals": dict(fill_plan_totals),
        "style_leak": None,
        "horizon_manipulation": None,
        "episodes_sha256": None,
    }
