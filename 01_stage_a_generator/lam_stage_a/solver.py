"""The symbolic oracle solver.

solve(query_payload, items) works only on payload, never on text. It builds a
key-value store by walking the given items in position order, with later
facts on the same (entity, attribute) overwriting earlier ones, resolves
links, applies constraints, and returns the answer or None when the given
items are insufficient.
"""


def _sorted_by_position(items):
    return sorted(items, key=lambda it: it.position)


def _build_fact_store(items):
    store = {}
    for it in _sorted_by_position(items):
        p = it.payload
        if p.get("kind") == "fact":
            store[(p["entity"], p["attribute"])] = p["value"]
    return store


def _build_link_store(items):
    store = {}
    for it in _sorted_by_position(items):
        p = it.payload
        if p.get("kind") == "link":
            store[(p["entity"], p["relation"])] = p["target"]
    return store


def _solve_fact_lookup(payload, items):
    store = _build_fact_store(items)
    value = store.get((payload["entity"], payload["attribute"]))
    if value is None:
        return None
    return [value]


def _solve_indirect_lookup(payload, items):
    facts = _build_fact_store(items)
    links = _build_link_store(items)
    target = links.get((payload["entity"], payload["relation"]))
    if target is None:
        return None
    value = facts.get((target, payload["attribute"]))
    if value is None:
        return None
    return [value]


def _solve_aggregate_lookup(payload, items):
    facts = _build_fact_store(items)
    values = []
    for entity in payload["entities"]:
        value = facts.get((entity, payload["attribute"]))
        if value is None:
            return None
        values.append(value)
    return values


def _solve_constraint_lookup(payload, items):
    task_class = payload["task_class"]
    forbidden = set()
    found_constraint = False
    candidates = None
    for it in _sorted_by_position(items):
        p = it.payload
        if p.get("kind") == "constraint" and p.get("task_class") == task_class:
            forbidden.add(p["forbidden_value"])
            found_constraint = True
        elif p.get("kind") == "candidates" and p.get("task_class") == task_class:
            candidates = list(p["values"])
    if candidates is None:
        return None
    if not found_constraint:
        return None
    allowed = [v for v in candidates if v not in forbidden]
    if len(allowed) != 1:
        return None
    return [allowed[0]]


_DISPATCH = {
    "fact_lookup": _solve_fact_lookup,
    "indirect_lookup": _solve_indirect_lookup,
    "aggregate_lookup": _solve_aggregate_lookup,
    "constraint_lookup": _solve_constraint_lookup,
}


def solve(query_payload, items):
    """Return the answer list computable from items alone, or None when
    items are insufficient. items is any iterable of Item objects."""
    kind = query_payload.get("kind")
    handler = _DISPATCH.get(kind)
    if handler is None:
        raise ValueError(f"solve does not recognise query payload kind {kind!r}.")
    return handler(query_payload, list(items))
