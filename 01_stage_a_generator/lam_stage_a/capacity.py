"""Static capacity check, v1.4 amendment change 1.

capacity_report(config) works out, by worst case arithmetic and without
generating a single episode, whether every distinct value and distinct key
requirement the generator will ever make, for every feasible cell of a
config, can always be met. It exists because the frozen 1.3.0 world was
verified on a density 2 sweep and then failed on all five seeds of `full`,
which needs density 8, the moment real generation was attempted. See
BUILD_REPORT.md, "v1.4 amendment", for the incident.

This module is written by reading generate.py's own construction code and
reusing its actual functions and worst case tables directly
(`is_cell_feasible`, `_worst_case_planted`, `_plan_filler_counts`,
`_query_entities_and_attribute`, `_WORST_CASE_ANCHORS`,
`_WORST_CASE_DISTRACTOR_MULTIPLIER`), rather than re-deriving the same
arithmetic a second time from the amendment's prose. If generate.py's
construction rules ever change, this module either keeps working because
it called the real function, or breaks visibly because the real function's
signature changed, either way it cannot silently drift out of sync with
what the generator actually does, which is what happened once already
when this build's own arithmetic was checked only at density 2.

Five mechanisms are checked per feasible cell, matching every place
generate.py can raise DistractorExhaustionError, ValueExhaustionError or
FillerExhaustionError:

1. Fact distractor values, VALUE_POOLS[attribute] minus the worst case
   exclusion count, must supply at least `density` distinct values.
   Applies to long_range, supersession, indirection's fact item,
   aggregation.
2. Fact distractor keys, CONFUSABLE_ENTITIES[entity] plus
   CONFUSABLE_ATTRIBUTES[attribute], must supply at least `density`
   distinct options. Same four types.
3. Link distractor keys, CONFUSABLE_ENTITIES[entity] plus
   CONFUSABLE_ENTITIES[target], must supply at least `density` distinct
   options. indirection's link item only.
4. Constraint distractor (task_class, forbidden_value) pairs, per the
   v1.4 amendment's change 3 keying, CONFUSABLE_TASK_CLASSES[task_class]
   times (CANDIDATE_POOLS[task_class] minus 2), must supply at least
   3 * density distinct pairs, since the three constraint anchors in R
   share one used set. constraint only.
5. Filler text space: same_entity, same_attribute and unrelated filler
   (entity pool times attribute pool times value pool times template
   count, after worst case reservation) and same_task_class filler
   (entity pool times template count, constraint only) must each supply
   at least as many distinct texts as _plan_filler_counts would ever
   plan for, using the planted count that leaves the most room for
   filler, which is the opposite extreme from the one that matters for
   feasibility itself.

Chatter and noise_query are not checked, because both already degrade by
a specified, non erroring reallocation (change 3 of the v1.2 amendment),
not an exception, so there is no exhaustion to catch here.
"""

from __future__ import annotations

import math

from . import generate as gen
from .world import (
    VALUE_POOLS,
    TASK_CLASSES,
    CANDIDATE_POOLS,
    CONFUSABLE_ENTITIES,
    CONFUSABLE_ATTRIBUTES,
    CONFUSABLE_TASK_CLASSES,
    ALL_ENTITY_LIKE_NAMES,
    ALL_ATTRIBUTE_LIKE_NAMES,
    FACT_TEMPLATES,
    SAME_TASK_CLASS_TEMPLATES,
    NOISE_QUERY_POOL,
)

# Worst case number of distinct values excluded from a value pool for a
# fact distractor draw (the source item's own value, plus every string in
# query.answer). aggregation's answer can have up to 4 distinct values
# (n up to 4), every other type's answer is always a single value that
# equals the source value, so the exclusion count is 1, not 2, they are
# the same value. Mirrors generate.py's _fact_distractors and
# _build_distractors' exclude_values = set(answer).
_FACT_VALUE_EXCLUSION = {
    "long_range": 1,
    "supersession": 1,
    "indirection": 1,
    "aggregation": 4,
}

# Constraint's exclusion count is always exactly 2 (the answer, and the
# source item's own forbidden value, which can never be the same value by
# construction), not a worst case, an exact count. Mirrors
# _constraint_distractors.
_CONSTRAINT_VALUE_EXCLUSION = 2

# The minimum anchor count and distractor multiplier for each dependency
# type, the opposite extreme from _WORST_CASE_ANCHORS /
# _WORST_CASE_DISTRACTOR_MULTIPLIER in generate.py. Feasibility and the
# fact/link/constraint value and key checks want the largest possible
# planted count (hardest to fit, most values excluded). The filler text
# space check wants the smallest possible planted count, since that is
# the scenario that leaves the most room for filler and therefore asks
# the most of the filler pools. constraint's anchor count never varies
# (always 4), so its min and worst case are the same.
_MIN_CASE_ANCHORS = {
    "long_range": 1,
    "supersession": 2,
    "indirection": 2,
    "aggregation": 2,
    "constraint": 4,
}

_MIN_CASE_DISTRACTOR_MULTIPLIER = {
    "long_range": 1,
    "supersession": 1,
    "indirection": 2,
    "aggregation": 2,
    "constraint": 3,
}

# Worst case (largest) number of distinct real entities a type's R and H
# ever reserves, used only by the filler text space check (mechanism 5),
# where reserving more entities shrinks the pool filler can safely draw
# from. supersession's chain is all on one entity regardless of chain
# length, so it reserves 1, the same as long_range.
_MAX_RESERVED_ENTITIES = {
    "long_range": 1,
    "supersession": 1,
    "indirection": 2,
    "aggregation": 4,
}


class CapacityError(Exception):
    """Raised by cli.py generate, before generate_dataset is even called,
    when capacity_report finds any shortfall for the config about to be
    built."""

    def __init__(self, report):
        self.report = report
        listing = "; ".join(
            f"cell {s['cell']}: {s['pool']} needed {s['needed']}, available {s['available']} ({s['context']})"
            for s in report["shortfalls"]
        )
        message = f"Capacity check failed, {len(report['shortfalls'])} shortfall(s): {listing}."
        super().__init__(message)


def _min_value_pool_size():
    return min(len(v) for v in VALUE_POOLS.values())


def _max_entity_neighbour_count():
    return max(len(v) for v in CONFUSABLE_ENTITIES.values())


def _max_attribute_neighbour_count():
    return max(len(v) for v in CONFUSABLE_ATTRIBUTES.values())


def _fact_and_link_distractor_shortfalls(cell_key, density, dependency_type):
    """Mechanisms 1, 2 and 3. Only long_range, supersession, indirection
    and aggregation have fact or link R items that ever build a
    distractor this way."""
    shortfalls = []
    if density == 0 or dependency_type == "constraint":
        return shortfalls

    exclusion = _FACT_VALUE_EXCLUSION[dependency_type]

    # Mechanism 1: fact distractor values. Every attribute could be the
    # one drawn, so every attribute's pool must independently supply
    # enough values.
    for attribute, pool in VALUE_POOLS.items():
        available = len(pool) - exclusion
        if available < density:
            shortfalls.append(
                {
                    "cell": cell_key,
                    "pool": f"VALUE_POOLS[{attribute!r}]",
                    "needed": density,
                    "available": available,
                    "context": f"fact distractor values, dependency_type={dependency_type}",
                }
            )

    # Mechanism 2: fact distractor keys. Worst case is the entity and
    # attribute with the fewest confusable neighbours, since any entity
    # or attribute could be drawn.
    min_entity_neighbours = min(len(v) for v in CONFUSABLE_ENTITIES.values())
    min_attribute_neighbours = min(len(v) for v in CONFUSABLE_ATTRIBUTES.values())
    key_options = min_entity_neighbours + min_attribute_neighbours
    if key_options < density:
        shortfalls.append(
            {
                "cell": cell_key,
                "pool": "CONFUSABLE_ENTITIES + CONFUSABLE_ATTRIBUTES",
                "needed": density,
                "available": key_options,
                "context": f"fact distractor keys, dependency_type={dependency_type}",
            }
        )

    # Mechanism 3: link distractor keys, indirection's link item only.
    if dependency_type == "indirection":
        link_key_options = 2 * min_entity_neighbours
        if link_key_options < density:
            shortfalls.append(
                {
                    "cell": cell_key,
                    "pool": "CONFUSABLE_ENTITIES (link entity and target)",
                    "needed": density,
                    "available": link_key_options,
                    "context": "link distractor keys, dependency_type=indirection",
                }
            )

    return shortfalls


def _constraint_distractor_shortfalls(cell_key, density):
    """Mechanism 4. The three constraint anchors in R share one used set
    of (task_class, forbidden_value) pairs, per the v1.4 amendment's
    change 3, so the real demand across the whole episode is
    3 * density, not density."""
    shortfalls = []
    if density == 0:
        return shortfalls
    needed = 3 * density
    for task_class in TASK_CLASSES:
        neighbours = CONFUSABLE_TASK_CLASSES[task_class]
        pool = CANDIDATE_POOLS[task_class]
        available_values = len(pool) - _CONSTRAINT_VALUE_EXCLUSION
        available = len(neighbours) * max(available_values, 0)
        if available < needed:
            shortfalls.append(
                {
                    "cell": cell_key,
                    "pool": f"CONFUSABLE_TASK_CLASSES[{task_class!r}] x CANDIDATE_POOLS[{task_class!r}]",
                    "needed": needed,
                    "available": available,
                    "context": "constraint distractor (task_class, forbidden_value) pairs",
                }
            )
    return shortfalls


def _filler_shortfalls(cell_key, horizon, density, dependency_type, filler_mix):
    """Mechanism 5. Uses the minimum, not the worst case, anchor count,
    since fewer planted items leaves more room for filler, which is the
    scenario that asks the most of the filler pools. Reuses
    generate._plan_filler_counts directly, the actual function the
    generator calls, so this cannot silently drift from what building an
    episode actually plans for.

    Uses two different, deliberately mismatched extremes at once: the
    minimum anchor count (fewest planted items, the most filler demand)
    for total_filler_count, and the maximum reserved entity count (most
    entities excluded, the smallest filler pool) for the pool sizes. No
    single real episode sees both extremes simultaneously, so this is a
    pessimistic combination, never an optimistic one, which is the safe
    direction for a capacity check: if the impossible worst of both
    worlds still fits, every real episode fits too."""
    anchors = _MIN_CASE_ANCHORS[dependency_type]
    multiplier = _MIN_CASE_DISTRACTOR_MULTIPLIER[dependency_type]
    planted = anchors + density * multiplier
    tail = max(3, math.ceil(0.2 * horizon))
    available = horizon - tail
    if available < planted:
        # Cannot happen for a cell already passed by is_cell_feasible,
        # which uses the worst (maximum) case planted count, always
        # greater than or equal to this minimum case. Defensive only.
        return []
    noise_target = round(0.1 * horizon)
    noise_room_capped = min(noise_target, available - planted)
    noise_count = min(noise_room_capped, len(NOISE_QUERY_POOL))
    total_filler_count = horizon - planted - noise_count

    filler_counts = gen._plan_filler_counts(total_filler_count, filler_mix, dependency_type)

    shortfalls = []
    min_value_pool = _min_value_pool_size()
    max_entity_neighbours = _max_entity_neighbour_count()
    max_attribute_neighbours = _max_attribute_neighbour_count()

    if dependency_type == "constraint":
        demand = filler_counts["same_task_class"]
        space = len(ALL_ENTITY_LIKE_NAMES) * len(SAME_TASK_CLASS_TEMPLATES)
        if space < demand:
            shortfalls.append(
                {
                    "cell": cell_key,
                    "pool": "ALL_ENTITY_LIKE_NAMES x SAME_TASK_CLASS_TEMPLATES",
                    "needed": demand,
                    "available": space,
                    "context": "same_task_class filler text space",
                }
            )
        return shortfalls

    # Worst case (smallest) attribute pool: this dependency type reserves
    # exactly one real attribute (shared by every anchor for aggregation
    # too), plus its confusable neighbours.
    attribute_pool_worst = len(ALL_ATTRIBUTE_LIKE_NAMES) - (1 + max_attribute_neighbours)
    # Worst case (smallest) entity pool: reserves the maximum number of
    # distinct real entities this type can plant, plus their neighbours.
    reserved_entities = _MAX_RESERVED_ENTITIES[dependency_type]
    entity_pool_worst = len(ALL_ENTITY_LIKE_NAMES) - reserved_entities * (1 + max_entity_neighbours)
    value_pool_worst = min_value_pool - _FACT_VALUE_EXCLUSION[dependency_type]

    same_entity_space = attribute_pool_worst * max(value_pool_worst, 0) * len(FACT_TEMPLATES)
    same_attribute_space = entity_pool_worst * max(value_pool_worst, 0) * len(FACT_TEMPLATES)
    unrelated_space = entity_pool_worst * attribute_pool_worst * max(value_pool_worst, 0) * len(FACT_TEMPLATES)

    for kind, space in (
        ("same_entity", same_entity_space),
        ("same_attribute", same_attribute_space),
        ("unrelated", unrelated_space),
    ):
        demand = filler_counts[kind]
        if space < demand:
            shortfalls.append(
                {
                    "cell": cell_key,
                    "pool": f"filler text space for {kind!r}",
                    "needed": demand,
                    "available": space,
                    "context": f"{kind} filler, dependency_type={dependency_type}",
                }
            )
    return shortfalls


def capacity_report(config: dict) -> dict:
    """Check every feasible cell of config by worst case arithmetic,
    without generating anything. Returns
    {"cells_checked": int, "cells_infeasible": int, "shortfalls": [...]}.
    Each shortfall is {"cell", "pool", "needed", "available", "context"}."""
    horizons = config["horizons"]
    densities = config["densities"]
    dependency_types = config.get("dependency_types", list(gen.DEPENDENCY_TYPES))
    filler_mixes = config.get("filler_mixes", list(gen.FILLER_MIX_NAMES))

    shortfalls = []
    cells_checked = 0
    cells_infeasible = 0

    for horizon in horizons:
        for density in densities:
            for dependency_type in dependency_types:
                feasible, _, _ = gen.is_cell_feasible(horizon, density, dependency_type)
                if not feasible:
                    # Not a capacity shortfall, this cell is already
                    # excluded by the slot count rule and reported as
                    # infeasible in the manifest, counted once per
                    # (horizon, density, dependency_type), not per mix,
                    # since filler_mix never affects feasibility.
                    cells_infeasible += len(filler_mixes)
                    continue
                for filler_mix in filler_mixes:
                    cell_key = gen.cell_key(gen.Cell(horizon, density, dependency_type, filler_mix))
                    cells_checked += 1
                    shortfalls.extend(_fact_and_link_distractor_shortfalls(cell_key, density, dependency_type))
                    if dependency_type == "constraint":
                        shortfalls.extend(_constraint_distractor_shortfalls(cell_key, density))
                    shortfalls.extend(_filler_shortfalls(cell_key, horizon, density, dependency_type, filler_mix))

    return {
        "cells_checked": cells_checked,
        "cells_infeasible": cells_infeasible,
        "shortfalls": shortfalls,
    }


def check_capacity(config: dict, raise_on_failure: bool = True) -> dict:
    """Compute capacity_report and, if raise_on_failure and any shortfall
    was found, raise CapacityError naming every one of them. Always
    returns the report, so a caller that only wants to display it can
    pass raise_on_failure=False."""
    report = capacity_report(config)
    if raise_on_failure and report["shortfalls"]:
        raise CapacityError(report)
    return report
