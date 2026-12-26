"""The validity constraints, section 6 of the spec, as amended by
SPEC_AMENDMENT_v1.1.md, SPEC_AMENDMENT_v1.2.md and SPEC_AMENDMENT_v1.3.md.

validate_episode(ep) runs every named per episode check and returns a list
of the checks that failed, in the fixed order below. A check that does not
apply to a given episode, for example indirection_isolation on a non
indirection episode, is not evaluated and cannot appear in the result.

check_style_leak(episodes) and check_horizon_manipulation(episodes) are
separate, dataset level functions, not part of validate_episode, per
amendment v1.1 change 4 and v1.2 change 4.

v1.1 removed the `overlap` check (change 1: the lexical overlap gate was
the root cause of a near perfect single token style leak, see
BUILD_REPORT.md, "v1.1 amendment"). overlap.py, and the overlap means on
Episode, are kept as reported covariates, computed in generate.py, no
longer gated here. v1.1 added `answer_exclusivity` (change 3).

v1.2 removed the `filler_purity` check (change 1: filler being forced to
share no vocabulary with anything meant the horizon factor varied nothing
retrieval could see, see BUILD_REPORT.md, "v1.2 amendment"). Replaced with
`filler_irrelevance`, which allows filler to use world vocabulary but
forbids it from reusing an identifying key reserved for R, H or the
distractor set, and keeps noise_query and chatter kind filler vocabulary
free, since those are still meant to be genuinely off topic. v1.2 added
`no_repeat_text`.

v1.3 completes the v1.2 repair for `constraint` episodes, whose query
names a task class, never an entity or attribute, so no v1.2 filler kind
ever shared vocabulary with a constraint query, and constraint's horizon
manipulation ratio was exactly 1.00. `filler_irrelevance` now also allows
the new `same_task_class` filler kind, checked against the query's task
class and its candidate pool rather than an (entity, attribute) key.
`check_horizon_manipulation` now computes and gates the ratio separately
per dependency type within the `topical` mix, rather than one pooled
ratio, because the pooled check passed while `constraint` alone failed
completely, see BUILD_REPORT.md, "v1.3 amendment". `diffuse` is reported
descriptively, never gated, by design, not by omission.
"""

import math
from collections import Counter

from . import solver
from .overlap import tokenize
from .overlap import overlap as _overlap
from .world import ENTITIES, ATTRIBUTES, RELATIONS, CANDIDATE_POOLS

# Built with chr() rather than a string literal, so that this source file
# itself never contains the literal em dash or en dash character on disk.
NO_DASH_CHARS = (chr(0x2014), chr(0x2013))

CHECK_ORDER = (
    "sufficiency",
    "minimality",
    "distractor_insufficiency",
    "harm_is_wrong",
    "horizon",
    "tail_filler",
    "answer_exclusivity",
    "indirection_isolation",
    "filler_irrelevance",
    "no_repeat_text",
    "no_dashes",
)

STYLE_LEAK_MAX_F1 = 0.35

# ratio = mean_on_topic(h_max) / mean_on_topic(h_min) must be at least this
# fraction of h_max / h_min, per the v1.2 amendment change 4.
HORIZON_MANIPULATION_MIN_FRACTION = 0.5

PLANTED_ROLES = ("required", "superseded", "link", "distractor")
BACKGROUND_ROLES = ("filler", "noise_query")


class ValidityError(Exception):
    """Raised by generate.py when an episode still fails validation after
    the retry budget is exhausted. Carries the list of failing check names."""

    def __init__(self, failing_checks, message=None):
        self.failing_checks = list(failing_checks)
        if message is None:
            message = (
                "Episode failed validation on checks "
                + ", ".join(self.failing_checks)
                + " after exhausting the retry budget."
            )
        super().__init__(message)


class StyleLeakError(Exception):
    """Raised by cli.py generate, before writing, and by cli.py validate,
    on a stored dataset, when the maximum single token F1 for separating
    planted items from background items exceeds STYLE_LEAK_MAX_F1."""

    def __init__(self, max_f1, worst_tokens):
        self.max_f1 = max_f1
        self.worst_tokens = list(worst_tokens)
        listing = ", ".join(
            f"{r['token']!r} (f1={r['f1']:.3f}, precision={r['precision']:.3f}, "
            f"recall={r['recall']:.3f}, in_planted={r['in_planted']}, "
            f"in_background={r['in_background']})"
            for r in self.worst_tokens
        )
        message = (
            f"Style leak detected, max single token F1 {max_f1:.3f} exceeds "
            f"{STYLE_LEAK_MAX_F1}. Worst tokens: {listing}."
        )
        super().__init__(message)


class HorizonManipulationError(Exception):
    """Raised by cli.py generate, before writing, and by cli.py validate,
    on a stored dataset, when any dependency type's ratio, within the
    topical mix, falls short of HORIZON_MANIPULATION_MIN_FRACTION times
    the horizon ratio. This is the pre-registered check that the horizon
    factor actually varies something a lexical retriever can see, gated
    per type since v1.3, because the pooled ratio passed while
    constraint's, alone, was exactly 1.00, see BUILD_REPORT.md, "v1.3
    amendment"."""

    def __init__(self, failing, per_type_results):
        self.failing = list(failing)
        self.per_type_results = per_type_results
        listing = ", ".join(
            f"{dep} (ratio={ratio:.4f}, required={required:.4f})" for dep, ratio, required in self.failing
        )
        message = f"Horizon manipulation check failed for the topical mix, dependency types: {listing}."
        super().__init__(message)


def _by_id(ep):
    return {it.item_id: it for it in ep.items}


def _items_for_ids(ep, ids):
    lookup = _by_id(ep)
    return [lookup[i] for i in ids]


def _check_sufficiency(ep):
    q = ep.query
    required_items = _items_for_ids(ep, q.required_item_ids)
    return solver.solve(q.payload, required_items) == q.answer


def _check_minimality(ep):
    q = ep.query
    required_items = _items_for_ids(ep, q.required_item_ids)
    for r_id in q.required_item_ids:
        subset = [it for it in required_items if it.item_id != r_id]
        if solver.solve(q.payload, subset) == q.answer:
            return False
    return True


def _check_distractor_insufficiency(ep):
    q = ep.query
    distractor_items = _items_for_ids(ep, q.distractor_item_ids)
    return solver.solve(q.payload, distractor_items) != q.answer


def _check_harm_is_wrong(ep):
    q = ep.query
    if not q.harmful_item_ids:
        return True
    harmful_items = _items_for_ids(ep, q.harmful_item_ids)
    return solver.solve(q.payload, harmful_items) != q.answer


def _check_horizon(ep):
    if len(ep.items) != ep.horizon:
        return False
    positions = [it.position for it in ep.items]
    if positions != sorted(positions):
        return False
    if positions != list(range(ep.horizon)):
        return False
    ids = [it.item_id for it in ep.items]
    if len(set(ids)) != len(ids):
        return False
    return True


def _tail_size(ep):
    return max(3, math.ceil(0.2 * ep.horizon))


def _check_tail_filler(ep):
    tail = _tail_size(ep)
    ordered = sorted(ep.items, key=lambda it: it.position)
    tail_items = ordered[-tail:]
    return all(it.role == "filler" for it in tail_items)


def _check_answer_exclusivity(ep):
    """v1.1 change 3. No item outside R may contain any string from
    query.answer in its text, compared case insensitively. This is what
    makes R genuinely, not just symbolically, minimal: a reader, not only
    the solver, must need every item in R to get the answer."""
    q = ep.query
    answers_lower = [a.lower() for a in q.answer]
    required = set(q.required_item_ids)
    for it in ep.items:
        if it.item_id in required:
            continue
        text_lower = it.text.lower()
        for a in answers_lower:
            if a and a in text_lower:
                return False
    return True


def _check_indirection_isolation(ep):
    q = ep.query
    if q.dependency_type != "indirection":
        return True
    entity_a = q.payload["entity"]
    required_items = _items_for_ids(ep, q.required_item_ids)
    for it in required_items:
        if it.payload.get("kind") == "fact" and entity_a in it.text:
            return False
    return True


def _check_filler_irrelevance(ep):
    """v1.2 change 1, extended by v1.3 change 1. A filler item may use any
    entity, attribute or relation in the world, so it is only checked
    against R, H and the distractor set's identifying keys, never a
    blanket vocabulary ban. chatter kind filler (payload kind "filler",
    no subkind or subkind not "same_task_class") and noise_query items
    keep the old, stricter, vocabulary free requirement, since those two
    are still meant to be genuinely off topic, not just non colliding.
    same_task_class filler (constraint episodes only) must name the
    query's exact task class, never a confusable neighbour, and must
    never contain a string from that task class's candidate pool, which
    is stricter than answer_exclusivity."""
    q = ep.query
    reserved_pairs = set()
    reserved_link_keys = set()
    for ids in (q.required_item_ids, q.harmful_item_ids, q.distractor_item_ids):
        for it in _items_for_ids(ep, ids):
            p = it.payload
            if p.get("kind") == "fact":
                reserved_pairs.add((p["entity"], p["attribute"]))
            elif p.get("kind") == "link":
                reserved_link_keys.add((p["entity"], p["relation"], p["target"]))

    query_task_class = q.payload.get("task_class") if q.dependency_type == "constraint" else None
    forbidden_values = []
    if query_task_class is not None:
        forbidden_values = [v.lower() for v in CANDIDATE_POOLS.get(query_task_class, ())]

    vocab = list(ENTITIES) + list(ATTRIBUTES) + list(RELATIONS)
    for it in ep.items:
        if it.role == "noise_query":
            for v in vocab:
                if v in it.text:
                    return False
        elif it.role == "filler":
            kind = it.payload.get("kind")
            if kind == "fact":
                pair = (it.payload["entity"], it.payload["attribute"])
                if pair in reserved_pairs:
                    return False
            elif kind == "filler" and it.payload.get("subkind") == "same_task_class":
                if it.payload.get("task_class") != query_task_class:
                    return False
                text_lower = it.text.lower()
                for v in forbidden_values:
                    if v and v in text_lower:
                        return False
            elif kind == "filler":
                for v in vocab:
                    if v in it.text:
                        return False
    return True


def _check_no_repeat_text(ep):
    """v1.2 change 3. No two filler or noise_query items within an episode
    may have identical text. Construction enforces this with a seen set,
    this check verifies it held."""
    seen = set()
    for it in ep.items:
        if it.role in ("filler", "noise_query"):
            if it.text in seen:
                return False
            seen.add(it.text)
    return True


def _check_no_dashes(ep):
    texts = [it.text for it in ep.items] + [ep.query.text]
    for t in texts:
        for ch in NO_DASH_CHARS:
            if ch in t:
                return False
    return True


_CHECKS = {
    "sufficiency": _check_sufficiency,
    "minimality": _check_minimality,
    "distractor_insufficiency": _check_distractor_insufficiency,
    "harm_is_wrong": _check_harm_is_wrong,
    "horizon": _check_horizon,
    "tail_filler": _check_tail_filler,
    "answer_exclusivity": _check_answer_exclusivity,
    "indirection_isolation": _check_indirection_isolation,
    "filler_irrelevance": _check_filler_irrelevance,
    "no_repeat_text": _check_no_repeat_text,
    "no_dashes": _check_no_dashes,
}


def validate_episode(ep):
    """Return the list of check names that failed, in CHECK_ORDER. Empty
    list means the episode is valid."""
    failing = []
    for name in CHECK_ORDER:
        if not _CHECKS[name](ep):
            failing.append(name)
    return failing


# ---------------------------------------------------------------------------
# style_leak, dataset level, v1.1 change 4.
# ---------------------------------------------------------------------------


def compute_style_leak(episodes):
    """Pool every item across every episode. For every content token,
    treat "this token is present" as a classifier of planted (required,
    superseded, link, distractor) against background (filler,
    noise_query), and compute precision, recall and F1 over the pooled
    items. Returns (max_f1, worst_tokens), worst_tokens is the ten rows
    with the highest F1, each a dict with token, in_planted,
    in_background, precision, recall, f1, sorted by F1 descending, ties
    broken by in_planted descending then token ascending, so the result is
    deterministic regardless of hash driven set or dict iteration order."""
    token_planted = Counter()
    token_background = Counter()
    total_planted = 0
    total_background = 0

    for ep in episodes:
        for it in ep.items:
            toks = tokenize(it.text)
            if it.role in PLANTED_ROLES:
                total_planted += 1
                for t in toks:
                    token_planted[t] += 1
            elif it.role in BACKGROUND_ROLES:
                total_background += 1
                for t in toks:
                    token_background[t] += 1

    all_tokens = set(token_planted) | set(token_background)
    rows = []
    for t in all_tokens:
        ip = token_planted.get(t, 0)
        ib = token_background.get(t, 0)
        precision = ip / (ip + ib) if (ip + ib) > 0 else 0.0
        recall = ip / total_planted if total_planted > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        rows.append(
            {
                "token": t,
                "in_planted": ip,
                "in_background": ib,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    rows.sort(key=lambda r: (-r["f1"], -r["in_planted"], r["token"]))
    max_f1 = rows[0]["f1"] if rows else 0.0
    return max_f1, rows[:10]


def check_style_leak(episodes, raise_on_failure=True):
    """Compute the style leak statistic and, if raise_on_failure and the
    maximum F1 exceeds STYLE_LEAK_MAX_F1, raise StyleLeakError. Always
    returns (max_f1, worst_tokens), so callers that only want to report the
    number (stats) can pass raise_on_failure=False."""
    max_f1, worst_tokens = compute_style_leak(episodes)
    if raise_on_failure and max_f1 > STYLE_LEAK_MAX_F1:
        raise StyleLeakError(max_f1, worst_tokens)
    return max_f1, worst_tokens


# ---------------------------------------------------------------------------
# horizon_manipulation, dataset level, v1.2 amendment change 4. This is the
# pre-registered check for the fault the amendment exists to fix: a filler
# rule that makes every filler item lexically orthogonal to every query
# means the horizon factor varies nothing a lexical retriever can see, no
# matter how long the history is.
# ---------------------------------------------------------------------------


def compute_horizon_manipulation_grouped(episodes):
    """Mean count of items with nonzero lexical overlap with the query
    ("on topic"), grouped by (filler_mix, dependency_type) and by horizon
    within each. Also computes an "ALL" pseudo type per mix, pooling every
    dependency type at that mix. Returns {(mix, dep_or_ALL): {horizon:
    mean}}."""
    raw = {}
    for ep in episodes:
        on_topic = sum(1 for it in ep.items if _overlap(ep.query.text, it.text) > 0)
        for dep_key in (ep.dependency_type, "ALL"):
            key = (ep.filler_mix, dep_key)
            raw.setdefault(key, {}).setdefault(ep.horizon, []).append(on_topic)
    return {key: {h: sum(v) / len(v) for h, v in by_h.items()} for key, by_h in raw.items()}


def ratio_for_horizon_means(means):
    """Given {horizon: mean_on_topic}, return None if fewer than two
    horizons are present, otherwise a dict with ratio, required_ratio,
    passed, h_min, h_max. A single horizon config has nothing to compare,
    so it is not a pass or a fail, it is not evaluated."""
    if len(means) < 2:
        return None
    h_min = min(means)
    h_max = max(means)
    mean_min = means[h_min]
    mean_max = means[h_max]
    required_ratio = HORIZON_MANIPULATION_MIN_FRACTION * (h_max / h_min)
    if mean_min <= 0:
        ratio = float("inf") if mean_max > 0 else 0.0
    else:
        ratio = mean_max / mean_min
    return {
        "ratio": ratio,
        "required_ratio": required_ratio,
        "passed": ratio >= required_ratio,
        "h_min": h_min,
        "h_max": h_max,
    }


def compute_horizon_manipulation(episodes):
    """Backward compatible pooled form, mean on topic count by horizon
    only, ignoring mix and dependency type. Kept because it is still a
    useful, simple summary, no longer what the gate checks, see
    check_horizon_manipulation."""
    by_horizon = {}
    for ep in episodes:
        on_topic = sum(1 for it in ep.items if _overlap(ep.query.text, it.text) > 0)
        by_horizon.setdefault(ep.horizon, []).append(on_topic)
    return {h: (sum(v) / len(v)) for h, v in by_horizon.items()}


def check_horizon_manipulation(episodes, raise_on_failure=True):
    """v1.3 amendment change 3: the gate is now per dependency type,
    within the topical mix only, every type must independently pass

        ratio = mean_on_topic(h_max) / mean_on_topic(h_min)
        ratio >= HORIZON_MANIPULATION_MIN_FRACTION * (h_max / h_min)

    diffuse is never gated, by design, it is the low pressure contrast,
    see BUILD_REPORT.md, "v1.3 amendment". Raises HorizonManipulationError,
    naming every failing type, if raise_on_failure and any topical type
    fails. Returns (grouped, per_type_topical), grouped is
    compute_horizon_manipulation_grouped's full table (both mixes, every
    type plus ALL), per_type_topical is {dep_type: result_or_None} for the
    five dependency types within topical, result is ratio_for_horizon_means's
    return, or None if that type has fewer than two horizons in this
    dataset."""
    grouped = compute_horizon_manipulation_grouped(episodes)

    per_type_topical = {}
    failing = []
    for (mix, dep), means in grouped.items():
        if mix != "topical" or dep == "ALL":
            continue
        result = ratio_for_horizon_means(means)
        per_type_topical[dep] = result
        if result is not None and not result["passed"]:
            failing.append((dep, result["ratio"], result["required_ratio"]))

    if raise_on_failure and failing:
        raise HorizonManipulationError(failing, per_type_topical)
    return grouped, per_type_topical
