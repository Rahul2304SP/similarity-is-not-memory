from lam_stage_a import capacity as cap
from lam_stage_a import generate as gen
from lam_stage_a.cli import PRESETS


def _full_config():
    preset = PRESETS["full"]
    return {
        "horizons": preset["horizons"],
        "densities": preset["densities"],
        "filler_mixes": preset["filler_mixes"],
        "dependency_types": list(gen.DEPENDENCY_TYPES),
    }


def test_capacity_report_finds_no_shortfall_for_full():
    # This is the test that was missing before the v1.4 amendment: the
    # frozen 1.3.0 world passed every earlier acceptance command, none of
    # which ever generated `full`, and died on all five seeds the first
    # time it was actually attempted, at density 8.
    report = cap.capacity_report(_full_config())
    assert report["shortfalls"] == []
    assert report["cells_checked"] > 0
    # 3 (horizon, density, dependency_type) combinations are infeasible by
    # the slot count rule at horizon 16, density 8 (aggregation,
    # indirection, constraint), times 2 filler mixes.
    assert report["cells_infeasible"] == 6


def test_capacity_report_finds_a_shortfall_at_density_20():
    # Proof the check has teeth: an extreme density no declared pool can
    # support, at every dependency type, and the shortfall names the pool.
    config = {
        "horizons": [1024],
        "densities": [20],
        "filler_mixes": ["topical"],
        "dependency_types": list(gen.DEPENDENCY_TYPES),
    }
    report = cap.capacity_report(config)
    assert report["shortfalls"]
    pools_named = {s["pool"] for s in report["shortfalls"]}
    assert any("VALUE_POOLS" in p for p in pools_named)
    for s in report["shortfalls"]:
        assert s["needed"] > s["available"]
        assert "cell" in s and "context" in s


def test_check_capacity_raises_on_shortfall_and_not_on_full():
    import pytest

    config = {
        "horizons": [1024],
        "densities": [20],
        "filler_mixes": ["topical"],
        "dependency_types": ["long_range"],
    }
    with pytest.raises(cap.CapacityError):
        cap.check_capacity(config, raise_on_failure=True)

    # Does not raise for the full preset's shape.
    cap.check_capacity(_full_config(), raise_on_failure=True)
