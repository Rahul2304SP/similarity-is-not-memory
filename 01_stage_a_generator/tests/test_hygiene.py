import ast
import pathlib
import sys

import pytest

from lam_stage_a import generate as gen
from lam_stage_a import validate as val
from lam_stage_a.world import ENTITIES, ATTRIBUTES, RELATIONS

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent.parent / "lam_stage_a"
REPO_ROOT = PACKAGE_DIR.parent

FORBIDDEN_MODULES = {"socket", "urllib", "requests", "http", "torch", "subprocess"}

# Built with chr() rather than a string literal, so this test file itself
# never contains the literal em dash or en dash character on disk.
NO_DASH_CHARS = (chr(0x2014), chr(0x2013))


def _package_files():
    return sorted(PACKAGE_DIR.glob("*.py"))


def _top_level_module(name: str) -> str:
    return name.split(".")[0]


def _imported_top_level_modules(tree: ast.AST):
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(_top_level_module(alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue  # relative import within the package, always allowed
            if node.module:
                modules.add(_top_level_module(node.module))
    return modules


@pytest.mark.parametrize("path", _package_files())
def test_no_imports_outside_standard_library(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = _imported_top_level_modules(tree)
    non_stdlib = modules - sys.stdlib_module_names
    assert not non_stdlib, f"{path} imports non standard library modules: {non_stdlib}"


@pytest.mark.parametrize("path", _package_files())
def test_no_forbidden_modules(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = _imported_top_level_modules(tree)
    hit = modules & FORBIDDEN_MODULES
    assert not hit, f"{path} imports forbidden modules: {hit}"


def _all_source_files():
    files = list(PACKAGE_DIR.glob("*.py"))
    tests_dir = REPO_ROOT / "tests"
    if tests_dir.exists():
        files += list(tests_dir.glob("*.py"))
    files.append(REPO_ROOT / "README.md")
    return [f for f in files if f.exists()]


@pytest.mark.parametrize("path", _all_source_files())
def test_no_dashes_in_source(path):
    text = path.read_text(encoding="utf-8")
    for ch in NO_DASH_CHARS:
        assert ch not in text, f"{path} contains a forbidden dash character."


def test_no_dashes_in_generated_output():
    config = {
        "dataset_name": "smoke",
        "master_seed": 5,
        "horizons": [16, 64],
        "densities": [0, 2],
        "episodes_per_type_per_cell": 2,
    }
    episodes = gen.generate_dataset(config).episodes
    for ep in episodes:
        for it in ep.items:
            for ch in NO_DASH_CHARS:
                assert ch not in it.text
        for ch in NO_DASH_CHARS:
            assert ch not in ep.query.text


def test_chatter_and_noise_query_purity_across_smoke_dataset():
    # v1.2 amendment, change 1: filler_purity is gone, fact shaped filler
    # (same_entity, same_attribute, unrelated) is now allowed, and expected,
    # to use world vocabulary. chatter kind filler (payload kind "filler",
    # no subkind) and noise_query items are still required to be genuinely
    # off topic. v1.3's same_task_class filler also has payload kind
    # "filler" but is allowed, expected, to use entity vocabulary, it is
    # excluded here by its subkind.
    config = {
        "dataset_name": "smoke",
        "master_seed": 6,
        "horizons": [16, 64],
        "densities": [0, 2],
        "episodes_per_type_per_cell": 2,
    }
    episodes = gen.generate_dataset(config).episodes
    vocab = list(ENTITIES) + list(ATTRIBUTES) + list(RELATIONS)
    checked = 0
    fact_shaped_checked = 0
    for ep in episodes:
        for it in ep.items:
            is_chatter = (
                it.role == "filler"
                and it.payload.get("kind") == "filler"
                and it.payload.get("subkind") != "same_task_class"
            )
            if it.role == "noise_query" or is_chatter:
                checked += 1
                for v in vocab:
                    assert v not in it.text
            elif it.role == "filler" and it.payload.get("kind") == "fact":
                fact_shaped_checked += 1
    assert checked > 0
    assert fact_shaped_checked > 0


# ---------------------------------------------------------------------------
# v1.4 amendment, change 2 and change 4: pool minimum sizes, and the
# vocabulary substring hygiene check across the whole world.
# ---------------------------------------------------------------------------


def test_value_and_candidate_pools_have_at_least_12_entries():
    from lam_stage_a.world import VALUE_POOLS, CANDIDATE_POOLS

    for attribute, pool in VALUE_POOLS.items():
        assert len(pool) >= 12, (attribute, len(pool))
        assert len(set(pool)) == len(pool), (attribute, "duplicate values")
    for task_class, pool in CANDIDATE_POOLS.items():
        assert len(pool) >= 12, (task_class, len(pool))
        assert len(set(pool)) == len(pool), (task_class, "duplicate values")


def _all_world_strings_by_source():
    """Every string in the world, tagged with where it came from, other
    than the pool values themselves. Mirrors change 4's list exactly:
    entity, attribute, relation and task class names and their confusable
    neighbours, every template's fixed text with its {slots} removed,
    every chatter line, every noise question and answer."""
    import re

    from lam_stage_a import world

    strings = {}

    def add(value, source):
        strings.setdefault(value, []).append(source)

    for e in world.ENTITIES:
        add(e, "ENTITIES")
    for e, neighbours in world.CONFUSABLE_ENTITIES.items():
        for n in neighbours:
            add(n, f"CONFUSABLE_ENTITIES[{e}]")
    for a in world.ATTRIBUTES:
        add(a, "ATTRIBUTES")
    for a, neighbours in world.CONFUSABLE_ATTRIBUTES.items():
        for n in neighbours:
            add(n, f"CONFUSABLE_ATTRIBUTES[{a}]")
    for r in world.RELATIONS:
        add(r, "RELATIONS")
    for t in world.TASK_CLASSES:
        add(t, "TASK_CLASSES")
    for t, neighbours in world.CONFUSABLE_TASK_CLASSES.items():
        for n in neighbours:
            add(n, f"CONFUSABLE_TASK_CLASSES[{t}]")
    for topic in world.FILLER_TOPICS:
        add(topic, "FILLER_TOPICS")
    for question, answer in world.NOISE_QUERY_POOL:
        add(question, "NOISE_QUERY_POOL question")
        add(answer, "NOISE_QUERY_POOL answer")

    template_groups = (
        "FACT_TEMPLATES",
        "CORRECTION_TEMPLATES",
        "LINK_TEMPLATES",
        "CONSTRAINT_TEMPLATES",
        "CANDIDATES_TEMPLATES",
        "FACT_QUERY_TEMPLATES",
        "INDIRECTION_QUERY_TEMPLATES",
        "AGGREGATION_QUERY_TEMPLATES",
        "CONSTRAINT_QUERY_TEMPLATES",
        "NOISE_QUERY_TEMPLATES",
        "SAME_TASK_CLASS_TEMPLATES",
    )
    for group_name in template_groups:
        for template in getattr(world, group_name):
            skeleton = re.sub(r"\{[^}]*\}", "", template)
            add(skeleton, f"{group_name} skeleton")

    return strings


def _all_pool_values():
    from lam_stage_a import world

    values = {}

    def add(value, source):
        values.setdefault(value, []).append(source)

    for attribute, pool in world.VALUE_POOLS.items():
        for v in pool:
            add(v, f"VALUE_POOLS[{attribute}]")
    for task_class, pool in world.CANDIDATE_POOLS.items():
        for v in pool:
            add(v, f"CANDIDATE_POOLS[{task_class}]")
    return values


def test_no_pool_value_is_a_substring_of_any_other_world_string():
    """v1.4 amendment, change 4. Answer exclusivity, and several other
    checks, use plain, case insensitive substring matching, which is only
    sound if no pool value can appear inside some other string in the
    world by accident. Checked against every other pool value, every
    entity, attribute, relation and task class name and confusable
    neighbour, every template's fixed text with its slots removed, every
    chatter line, and every noise question and answer."""
    other_strings = _all_world_strings_by_source()
    pool_values = _all_pool_values()

    # Pool values also count as "other strings" for each other, so a
    # value must not be a substring of a different pool value either.
    combined = dict(other_strings)
    for v, srcs in pool_values.items():
        combined.setdefault(v, [])
        combined[v] = combined[v] + srcs

    combined_lower = {}
    for s, srcs in combined.items():
        combined_lower.setdefault(s.lower(), []).extend(srcs)

    violations = []
    for pv, psrcs in pool_values.items():
        pvl = pv.lower()
        if not pvl:
            continue
        for other_lower, other_srcs in combined_lower.items():
            if other_lower == pvl:
                continue
            if pvl in other_lower:
                violations.append((pv, psrcs, other_lower, other_srcs))

    assert violations == [], violations


# ---------------------------------------------------------------------------
# v1.5 amendment, change 2: the reverse direction, whether a world name
# appears inside a pool value, by token run rather than plain substring.
# ---------------------------------------------------------------------------


def _tokens(s: str):
    import re

    return tuple(t for t in re.split(r"[^a-z0-9]+", s.lower()) if t)


def _contains_token_run(haystack_tokens, needle_tokens) -> bool:
    """True if needle_tokens appears as a contiguous run inside
    haystack_tokens. An empty needle never matches."""
    n = len(needle_tokens)
    if n == 0:
        return False
    h = len(haystack_tokens)
    for start in range(h - n + 1):
        if haystack_tokens[start:start + n] == needle_tokens:
            return True
    return False


def _all_world_names_by_source():
    """Every world name: every entity, attribute, relation and task class,
    and every confusable neighbour of each. Not templates, not filler, not
    the noise query pool, those are not "names"."""
    from lam_stage_a import world

    names = {}

    def add(value, source):
        names.setdefault(value, []).append(source)

    for e in world.ENTITIES:
        add(e, "ENTITIES")
    for e, neighbours in world.CONFUSABLE_ENTITIES.items():
        for n in neighbours:
            add(n, f"CONFUSABLE_ENTITIES[{e}]")
    for a in world.ATTRIBUTES:
        add(a, "ATTRIBUTES")
    for a, neighbours in world.CONFUSABLE_ATTRIBUTES.items():
        for n in neighbours:
            add(n, f"CONFUSABLE_ATTRIBUTES[{a}]")
    for r in world.RELATIONS:
        add(r, "RELATIONS")
    for t in world.TASK_CLASSES:
        add(t, "TASK_CLASSES")
    for t, neighbours in world.CONFUSABLE_TASK_CLASSES.items():
        for n in neighbours:
            add(n, f"CONFUSABLE_TASK_CLASSES[{t}]")

    return names


def _find_world_name_in_value_violations(world_names, pool_values):
    """Return the list of (world_name, name_sources, pool_value,
    value_sources) triples where a world name's token sequence appears as a
    contiguous run inside a pool value's token sequence. A name is never
    checked against itself, token for token."""
    violations = []
    for name, name_srcs in world_names.items():
        name_tokens = _tokens(name)
        for value, value_srcs in pool_values.items():
            if value.lower() == name.lower():
                continue
            value_tokens = _tokens(value)
            if _contains_token_run(value_tokens, name_tokens):
                violations.append((name, name_srcs, value, value_srcs))
    return violations


def test_no_world_name_appears_as_a_token_run_inside_any_pool_value():
    """v1.5 amendment, change 2: the reverse direction of the v1.4 substring
    check. Matching is token aware: lowercase, split on non alphanumeric
    characters, and a name matches a value only if the name's token
    sequence appears as a contiguous run in the value's token sequence. So
    "owner" matches "owner only", and does not match "owners"."""
    world_names = _all_world_names_by_source()
    pool_values = _all_pool_values()

    violations = _find_world_name_in_value_violations(world_names, pool_values)
    assert violations == [], violations


def test_world_name_in_value_check_has_teeth():
    """Prove the new direction actually catches something: inject a value
    containing an entity name into a copy of the pools and assert the
    check reports it. This never touches the real VALUE_POOLS or
    CANDIDATE_POOLS, only local copies."""
    from lam_stage_a import world

    world_names = _all_world_names_by_source()

    planted_pool_values = {}

    def add(value, source):
        planted_pool_values.setdefault(value, []).append(source)

    for attribute, pool in world.VALUE_POOLS.items():
        for v in pool:
            add(v, f"VALUE_POOLS[{attribute}]")
    for task_class, pool in world.CANDIDATE_POOLS.items():
        for v in pool:
            add(v, f"CANDIDATE_POOLS[{task_class}]")

    # Plant an entity name inside a brand new value string, and make sure
    # that new string is not itself equal to any real world name or pool
    # value, so it can only be flagged through the token run match.
    planted_value = "atlas backup copy"
    add(planted_value, "planted[test]")

    violations = _find_world_name_in_value_violations(world_names, planted_pool_values)
    flagged_names = {name for name, _srcs, value, _vsrcs in violations if value == planted_value}
    assert "atlas" in flagged_names, violations
