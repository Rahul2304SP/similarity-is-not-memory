import copy
import csv
import functools
import json

import pytest

import synth_run
from lam_analysis import bootstrap as bs
from lam_analysis import decision as dec
from lam_analysis.cli import aggregate
from lam_analysis.load import Run, check_complete
from lam_harness import config
from lam_harness.errors import (
    ArmSetError,
    MissingCellsError,
    PartialRunError,
    OutputExistsError,
    RecomputeMismatchError,
    SampleRefusedError,
)

R = 300  # resamples, for speed
DC = (1024, 8)


def run_decision(models, hit, stale=lambda m, c: 0.0, diffuse=True):
    run, _, _ = synth_run.make_run(models, hit, stale, diffuse)
    return dec.decide(run, bs.make_rng(), R)


def at_dc(cell):
    return cell[0] == 1024 and cell[1] == 8 and cell[2] == "topical"


# ------------------------------------------------------------ branches
def test_branch_function_boundaries():
    assert dec.section9_branch(0.0, -0.01, 0.04) == dec.BRANCH_NULL
    assert dec.section9_branch(0.05, 0.0, 0.09) == dec.BRANCH_NULL
    assert dec.section9_branch(0.0500001, 0.0, 0.5) == dec.BRANCH_WEAK
    assert dec.section9_branch(0.20, 0.15, 0.3) == dec.BRANCH_WEAK
    assert dec.section9_branch(0.2001, 0.11, 0.3) == dec.BRANCH_REAL


def test_former_holes_now_land_in_the_middle_branch():
    # G at or below 0.05 whose interval does not exclude 0.10 (PROTOCOL 12.8 item 1)
    assert dec.section9_branch(0.05, 0.0, 0.12) == dec.BRANCH_WEAK
    assert dec.section9_branch(0.04, -0.02, 0.10) == dec.BRANCH_WEAK  # hi equal to 0.10 does not exclude it
    # G above 0.20 whose interval does not exclude 0.10
    assert dec.section9_branch(0.25, 0.09, 0.4) == dec.BRANCH_WEAK
    assert dec.section9_branch(0.25, 0.10, 0.4) == dec.BRANCH_WEAK  # lo equal to 0.10 does not exclude it
    assert not hasattr(dec, "BRANCH_LOW_WIDE") and not hasattr(dec, "BRANCH_HIGH_WIDE")
    assert set(dec.ACTIONS) == {dec.BRANCH_NULL, dec.BRANCH_WEAK, dec.BRANCH_REAL}


def test_decide_lands_in_null_branch():
    out = run_decision(["a"], lambda m, c: 1.0)
    assert out["branch"] == dec.BRANCH_NULL
    assert out["G"]["similarity_a"]["topical"]["value"] == 0.0
    assert out["bm25_trigger"]["fired"] is False


def test_decide_lands_in_weak_branch():
    out = run_decision(["a"], lambda m, c: 0.9 if at_dc(c) else 1.0)
    assert out["branch"] == dec.BRANCH_WEAK
    assert out["G"]["similarity_a"]["topical"]["value"] == pytest.approx(0.1)
    assert out["bm25_trigger"]["fired"] is False


def test_decide_lands_in_real_branch_and_fires_bm25():
    out = run_decision(["a"], lambda m, c: 0.4 if at_dc(c) else 1.0)
    assert out["branch"] == dec.BRANCH_REAL
    g = out["G"]["similarity_a"]["topical"]
    assert g["value"] == pytest.approx(0.6) and g["lo"] > 0.10
    assert out["bm25_trigger"]["fired"] is True


def test_decision_model_is_the_one_with_smaller_g():
    hit = lambda m, c: ({"a": 0.2, "b": 0.7}[m] if at_dc(c) else 1.0)
    out = run_decision(["a", "b"], hit)
    assert out["G"]["similarity_a"]["topical"]["value"] > out["G"]["similarity_b"]["topical"]["value"]
    assert out["decision_model"] == "similarity_b"
    assert out["branch"] == dec.section9_branch(*[out["G"]["similarity_b"]["topical"][k] for k in ("value", "lo", "hi")])
    swapped = run_decision(["a", "b"], lambda m, c: ({"a": 0.7, "b": 0.2}[m] if at_dc(c) else 1.0))
    assert swapped["decision_model"] == "similarity_a"


def test_bm25_trigger_fires_for_either_model_only_above_020_with_interval_excluding_010():
    assert dec.bm25_trigger_fires(0.21, 0.11) is True
    assert dec.bm25_trigger_fires(0.20, 0.15) is False  # not above 0.20
    assert dec.bm25_trigger_fires(0.30, 0.10) is False  # interval does not exclude 0.10
    assert dec.bm25_trigger_fires(0.30, 0.05) is False
    # one weak model and one strong failing model: the trigger fires although the decision model is the weak one
    out = run_decision(["a", "b"], lambda m, c: ({"a": 0.2, "b": 0.95}[m] if at_dc(c) else 1.0))
    assert out["decision_model"] == "similarity_b"
    assert out["bm25_trigger"]["per_model"] == {"similarity_a": True, "similarity_b": False}
    assert out["bm25_trigger"]["fired"] is True


def test_sign_differs_needs_one_value_above_zero_and_the_other_below_zero():
    assert dec.signs_differ(0.3, -0.1) is True
    assert dec.signs_differ(-0.3, 0.1) is True
    assert dec.signs_differ(0.3, 0.0) is False  # M5: zero has no sign
    assert dec.signs_differ(0.0, -0.1) is False
    assert dec.signs_differ(0.0, 0.0) is False
    assert dec.signs_differ(0.2, 0.1) is False


def test_g_of_zero_in_one_mix_and_positive_in_the_other_is_not_a_sign_change():
    def hit(m, c):
        return 0.5 if at_dc(c) else 1.0  # topical G 0.5, diffuse G exactly 0

    out = run_decision(["a"], hit)
    assert out["G"]["similarity_a"]["topical"]["value"] == pytest.approx(0.5)
    assert out["G"]["similarity_a"]["diffuse"]["value"] == 0.0
    assert out["G"]["similarity_a"]["sign_differs_between_mixes"] is False


# ------------------------------------------------------------ hypotheses
def hyp(hit, stale=lambda m, c: 0.0, **kw):
    """The decision model's numbers for H1 to H4 on a single model run."""
    run, _, _ = synth_run.make_run(["a"], hit, stale, True, **kw)
    out = dec.decide(run, bs.make_rng(), R)
    assert out["hypotheses"]["decision_model"]["model"] == "similarity_a"
    return out["hypotheses"]["decision_model"]["numbers"]


def base_hit(c, typ=None):
    return 1.0


def test_h1_true_when_similarity_degrades_and_oracle_does_not():
    def hit(m, c):
        return 1.0 if c[0] <= 64 else 0.3  # similarity falls at 256 and 1024, at both densities

    h = hyp(hit)["H1"]
    assert h["survives"] is True
    for d in ("2", "8"):
        assert h["by_density"][d]["average_over_types"]["counts"] is True


def test_h1_false_when_flat_or_only_one_density_degrades():
    assert hyp(lambda m, c: 1.0)["H1"]["survives"] is False
    only_d2 = hyp(lambda m, c: 0.3 if (c[1] == 2 and c[0] == 1024) else 1.0)["H1"]
    assert only_d2["by_density"]["2"]["average_over_types"]["counts"] is True
    assert only_d2["by_density"]["8"]["average_over_types"]["counts"] is False
    assert only_d2["survives"] is False


def test_h1_below_noise_floor_does_not_count():
    # a 0.01 average drop (one type of five loses 1 of 20 episodes... built as a tiny fall) is below 0.02
    def hit(m, c):
        return 0.9 if (c[0] == 1024 and c[3] == "long_range") else 1.0

    h = hyp(hit)["H1"]["by_density"]["8"]["average_over_types"]
    assert h["value"] == pytest.approx(0.02) or h["value"] < 0.021
    assert h["counts"] is False  # 0.02 does not exceed the 0.02 floor


def test_h2_true_and_false():
    def hit_true(m, c):
        if at_dc(c):
            return {"long_range": 1.0, "supersession": 0.2, "indirection": 0.2}.get(c[3], 1.0)
        return 1.0

    assert hyp(hit_true)["H2"]["survives"] is True
    only_ss = hyp(lambda m, c: 0.2 if (at_dc(c) and c[3] == "supersession") else 1.0)["H2"]
    assert only_ss["supersession_minus_long_range"]["counts"] is True
    assert only_ss["indirection_minus_long_range"]["counts"] is False
    assert only_ss["survives"] is False
    assert hyp(lambda m, c: 0.5 if at_dc(c) else 1.0)["H2"]["survives"] is False  # all types alike


def test_h3_survives_where_stale_above_fresh_is_clearly_higher_than_the_chance_rate():
    # |H| = 2 on every episode, so the chance rate is 2/3; similarity is stale above fresh on every episode
    h = hyp(lambda m, c: 1.0, stale=lambda m, c: 1.0 if at_dc(c) else 0.0)["H3"]
    assert h["survives"] is True and h["verdict"] == "survives"
    d = h["stale_above_fresh_difference"]
    assert d["value"] == pytest.approx(1 / 3) and d["counts"] is True and d["deciding"] is True
    assert h["chance_rate"]["value"] == pytest.approx(2 / 3)
    assert h["stale_above_fresh_by_arm"]["similarity_a"]["value"] == 1.0
    assert h["stale_above_fresh_by_arm"]["random"]["value"] == 0.0
    # the realised random difference and harm@8 are reported under their own keys, neither deciding
    rd = h["random_realised_stale_difference_not_deciding"]
    assert rd["value"] == pytest.approx(1.0) and rd["deciding"] is False
    hd = h["harm_at_8_difference_not_deciding"]
    assert hd["value"] == pytest.approx(2 / 8) and hd["deciding"] is False


def test_h3_rows_at_the_chance_rate_fail_whatever_the_realised_random_draw():
    # |H| = 1, chance rate 0.5; similarity is stale above fresh on exactly half of the episodes
    for random_share in (0.0, 0.5, 1.0):
        h = hyp(lambda m, c: 1.0, stale=lambda m, c: 0.5 if at_dc(c) else 0.0, n_harm=1,
                random_stale=lambda c, r=random_share: r if at_dc(c) else 0.0)["H3"]
        assert h["chance_rate"]["value"] == pytest.approx(0.5)
        assert h["stale_above_fresh_by_arm"]["similarity_a"]["value"] == pytest.approx(0.5)
        assert h["stale_above_fresh_difference"]["value"] == pytest.approx(0.0, abs=1e-12)
        assert h["survives"] is False and h["verdict"] == "fails"
        # the realised random arm moves its own (non deciding) difference, never the verdict
        assert h["random_realised_stale_difference_not_deciding"]["value"] == pytest.approx(0.5 - random_share)


def test_h3_rows_clearly_above_the_chance_rate_survive_even_when_the_realised_random_share_is_high():
    # chance rate 0.5, similarity stale above fresh on every episode, random's realised share 100 percent:
    # against the realised draw the difference would be 0 (the old rule failed it), against the chance rate it is 0.5
    h = hyp(lambda m, c: 1.0, stale=lambda m, c: 1.0 if at_dc(c) else 0.0, n_harm=1,
            random_stale=lambda c: 1.0 if at_dc(c) else 0.0)["H3"]
    assert h["random_realised_stale_difference_not_deciding"]["value"] == pytest.approx(0.0)
    assert h["stale_above_fresh_difference"]["value"] == pytest.approx(0.5)
    assert h["survives"] is True and h["verdict"] == "survives"


def test_h3_fails_when_harm_beats_random_but_stale_above_fresh_is_at_or_below_the_chance_rate():
    # similarity puts the harmful items at ranks 2 and 3 (harm@8 = 0.25 against random 0), with the
    # required item first on most episodes; stale above fresh is 0.5, below the chance rate of 2/3
    stale = lambda m, c: 0.5 if at_dc(c) else 0.0
    h = hyp(lambda m, c: 1.0, stale=stale, harm_top=lambda m, c: 1.0, random_stale=lambda c: 0.5 if at_dc(c) else 0.0)["H3"]
    hd = h["harm_at_8_difference_not_deciding"]
    assert hd["value"] == pytest.approx(0.25) and hd["lo"] > 0.02  # harm@8 alone would have said survives
    assert h["stale_above_fresh_by_arm"]["similarity_a"]["value"] == pytest.approx(0.5)
    assert h["stale_above_fresh_by_arm"]["random"]["value"] == pytest.approx(0.5)
    assert h["stale_above_fresh_difference"]["value"] == pytest.approx(0.5 - 2 / 3)
    assert h["survives"] is False and h["verdict"] == "fails"
    # same thing with no stale item at all on either arm
    h0 = hyp(lambda m, c: 1.0, harm_top=lambda m, c: 1.0)["H3"]
    assert h0["harm_at_8_difference_not_deciding"]["value"] == pytest.approx(0.25)
    assert h0["verdict"] == "fails"


def test_h3_uses_the_counting_rule():
    # |H| = 1, chance rate 0.5. A difference of 0.1 exceeds 0.02, but its interval reaches zero: not counted
    h = hyp(lambda m, c: 1.0, stale=lambda m, c: 0.6 if at_dc(c) else 0.0, n_harm=1)["H3"]
    assert h["stale_above_fresh_difference"]["value"] == pytest.approx(0.1)
    assert h["stale_above_fresh_difference"]["lo"] <= 0.0 and h["verdict"] == "fails"
    # 90 percent stale above fresh: a difference of 0.4 with an interval above zero counts
    h = hyp(lambda m, c: 1.0, stale=lambda m, c: 0.9 if at_dc(c) else 0.0, n_harm=1)["H3"]
    assert h["stale_above_fresh_difference"]["value"] == pytest.approx(0.4)
    assert h["verdict"] == "survives"
    assert hyp(lambda m, c: 1.0)["H3"]["verdict"] == "fails"


def at_h4(horizon_to_missing_types):
    """hit(model, cell): at density 8 topical the listed types miss on half the episodes, so k* equals the horizon."""

    def hit(m, c):
        if c[1] == 8 and c[2] == "topical" and c[3] in horizon_to_missing_types.get(c[0], ()):
            return 0.5
        return 1.0

    return hit


def test_h4_true_and_false():
    def hit_true(m, c):
        return 0.5 if c[1] == 8 else 1.0  # missing episodes sit at rank = horizon, so k* = horizon

    t = hyp(hit_true)["H4"]
    assert t["survives"] is True
    ks = {h: t["kstar_by_horizon"][str(h)]["value"] for h in (64, 256, 1024)}
    assert ks == {64: 64.0, 256: 256.0, 1024: 1024.0}
    assert hyp(lambda m, c: 1.0)["H4"]["survives"] is False
    assert hyp(lambda m, c: 1.0)["H4"]["verdict"] == "fails"
    flat_then_up = hyp(lambda m, c: 0.5 if (c[1] == 8 and c[0] == 1024) else 1.0)["H4"]
    assert flat_then_up["steps"]["64_to_256"]["counts"] is False
    assert flat_then_up["steps"]["256_to_1024"]["counts"] is True
    assert flat_then_up["survives"] is False and flat_then_up["verdict"] == "fails"


def _summary(value, lo=0.5, spread=0.0):
    return {"value": value, "lo": lo, "hi": value + 1.0, "seed_spread": spread}


def test_h4_step_floor_in_items_unit():
    # half an item fails even though it exceeds the 0.02 noise floor, has lo above 0 and zero seed spread
    j = dec.h4_step_judged(_summary(0.5, lo=0.4), 1.0)
    assert j["counts"] is False and j["min_items_required"] == 1.0
    # one item from a lower value of 40 fails, because 10 percent of 40 is 4
    j = dec.h4_step_judged(_summary(1.0), 40.0)
    assert j["counts"] is False and j["min_items_required"] == pytest.approx(4.0)
    # exactly 4 items from 40 counts (at least), and 3.9 does not
    assert dec.h4_step_judged(_summary(4.0), 40.0)["counts"] is True
    assert dec.h4_step_judged(_summary(3.9), 40.0)["counts"] is False
    # one item from 9 counts (10 percent is 0.9, so the 1 item minimum is the floor)
    assert dec.h4_step_judged(_summary(1.0), 9.0)["counts"] is True
    # the other two conditions still apply
    assert dec.h4_step_judged(_summary(5.0, lo=0.0), 40.0)["counts"] is False  # interval reaches zero
    assert dec.h4_step_judged(_summary(5.0, lo=1.0, spread=5.0), 40.0)["counts"] is False  # not above the seed spread


def test_h4_sub_item_step_fails_end_to_end():
    # supersession alone has k* of 3 at horizon 256 (2 of 10 episodes stale, rank 3), every other type has k* of 1:
    # the type average rises by 2 / 5 = 0.4 items, which exceeds 0.02 and has an interval above zero
    def stale(m, c):
        return 0.2 if (c[0] == 256 and c[1] == 8 and c[2] == "topical") else 0.0

    h = hyp(lambda m, c: 1.0, stale=stale)["H4"]
    step = h["steps"]["64_to_256"]
    assert step["value"] == pytest.approx(0.4) and step["lo"] > 0.02 and step["value"] > step["seed_spread"]
    assert step["min_items_required"] == 1.0
    assert step["counts"] is False
    assert h["verdict"] == "fails" and h["survives"] is False


def test_h4_censored_label_when_over_half_the_values_at_1024_equal_1024():
    # three of five types miss entirely at 1024 (k* = 1024), one at 256 (k* = 256), none at 64 (k* = 1)
    cens = at_h4({1024: ("long_range", "supersession", "indirection"), 256: ("long_range",)})
    h = hyp(cens)["H4"]
    assert h["censored_share_by_horizon"]["1024"]["share"] == pytest.approx(0.6)
    assert h["censored_share_by_horizon"]["1024"]["n_values"] == 25
    assert h["censored_share_by_horizon"]["256"]["share"] == pytest.approx(0.2)
    assert h["censored_share_by_horizon"]["64"]["share"] == 0.0
    assert h["steps"]["64_to_256"]["counts"] and h["steps"]["256_to_1024"]["counts"]
    assert h["verdict"] == "survives_censored" and h["survives"] is True
    # two of five is 0.4: not over half, so a plain survives
    ok = hyp(at_h4({1024: ("long_range", "supersession"), 256: ("long_range",)}))["H4"]
    assert ok["censored_share_by_horizon"]["1024"]["share"] == pytest.approx(0.4)
    assert ok["verdict"] == "survives"
    # no miss anywhere: share zero and the verdict is fails
    none = hyp(lambda m, c: 1.0)["H4"]
    assert none["censored_share_by_horizon"]["1024"]["share"] == 0.0 and none["verdict"] == "fails"


def test_censored_share_at_helper_counts_per_seed_per_type_values():
    run, _, _ = synth_run.make_run(["a"], at_h4({1024: ("long_range", "supersession")}))
    share, n = dec.censored_share_at(run, "similarity_a", 1024, 8, "topical")
    assert share == pytest.approx(0.4) and n == 25


# ------------------------------------------------------------ both models
def test_both_models_are_reported_and_models_disagree_lists_a_built_difference():
    # equal G (recall 1 everywhere), so the decision model is similarity_a by the name tie break;
    # model a prefers the stale item on every supersession episode in the decision cell, model b never does
    def stale(m, c):
        return 1.0 if (m == "a" and at_dc(c)) else 0.0

    run, _, _ = synth_run.make_run(["a", "b"], lambda m, c: 1.0, stale)
    out = dec.decide(run, bs.make_rng(), R)
    assert out["decision_model"] == "similarity_a" and out["other_model"] == "similarity_b"
    h = out["hypotheses"]
    assert set(h) == {"decision_model", "other_model"}
    assert h["decision_model"]["model"] == "similarity_a" and h["other_model"]["model"] == "similarity_b"
    for side in ("decision_model", "other_model"):
        assert set(h[side]["verdicts"]) == {"H1", "H2", "H3", "H4"}
        assert set(h[side]["numbers"]) == {"H1", "H2", "H3", "H4"}
    assert h["decision_model"]["verdicts"]["H3"] == "survives"
    assert h["other_model"]["verdicts"]["H3"] == "fails"
    assert out["models_disagree"] == ["H3"]


def test_models_disagree_is_empty_when_verdicts_match_and_a_single_model_has_no_other():
    run, _, _ = synth_run.make_run(["a", "b"], lambda m, c: 1.0)
    out = dec.decide(run, bs.make_rng(), R)
    assert out["models_disagree"] == []
    assert out["hypotheses"]["decision_model"]["verdicts"] == out["hypotheses"]["other_model"]["verdicts"]
    one = run_decision(["a"], lambda m, c: 1.0)
    assert one["other_model"] is None and one["hypotheses"]["other_model"] is None and one["models_disagree"] == []


def test_models_disagree_carries_the_h4_label():
    # model b misses half at density 8 everywhere (survives_censored), model a never misses (fails); G is smaller for a
    hit = lambda m, c: (0.5 if (m == "b" and c[1] == 8) else 1.0)
    run, _, _ = synth_run.make_run(["a", "b"], hit)
    out = dec.decide(run, bs.make_rng(), R)
    assert out["decision_model"] == "similarity_a"
    assert out["hypotheses"]["decision_model"]["verdicts"]["H4"] == "fails"
    assert out["hypotheses"]["other_model"]["verdicts"]["H4"] == "survives_censored"
    assert "H4" in out["models_disagree"]


def test_more_than_two_similarity_arms_is_refused():
    run, _, _ = synth_run.make_run(["a", "b", "c"])
    with pytest.raises(MissingCellsError):
        dec.decide(run, bs.make_rng(), R)


def test_seed_spread_of_a_difference_is_max_minus_min_of_the_per_seed_values():
    assert bs.seed_spread_of_difference([0.1, 0.4, 0.2, 0.3, 0.25]) == pytest.approx(0.3)
    e = bs.est(bs.make_rng(), [[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], bs.mean_reducer, 50)
    assert bs.summarise(e)["seed_spread"] == bs.seed_spread_of_difference(e.seeds) == pytest.approx(1.0)


# ------------------------------------------------------------ recomputation and completeness
def test_recomputation_mismatch_raises_naming_expected_and_found():
    run, episodes, rows = synth_run.make_run(["a"], diffuse=False)
    bad = copy.deepcopy(rows)
    victim = next(r for r in bad if r["arm"] == "similarity_a")
    victim["recall"]["8"] = 0.5
    with pytest.raises(RecomputeMismatchError) as exc:
        Run({"sample": None}, episodes, bad)
    assert "recall@8" in str(exc.value) and "0.5" in str(exc.value)
    bad2 = copy.deepcopy(rows)
    next(r for r in bad2 if r["arm"] == "oracle")["last_required_rank"] = 5
    with pytest.raises(RecomputeMismatchError):
        Run({"sample": None}, episodes, bad2)
    bad3 = copy.deepcopy(rows)
    next(r for r in bad3 if r["episode_id"].endswith("supersession-000") and r["arm"] == "random")["stale_above_fresh"] = True
    with pytest.raises(RecomputeMismatchError):
        Run({"sample": None}, episodes, bad3)


def test_incomplete_run_is_refused_when_full():
    run, _, _ = synth_run.make_run(["a"], diffuse=False)
    with pytest.raises(MissingCellsError):
        check_complete(run)


@functools.lru_cache(maxsize=1)
def full_grid():
    """The 114 cells of the full grid, 40 episodes per seed and cell, the five core arms."""
    from lam_harness.data import expected_cells

    return synth_run.build_rows(
        expected_cells(), ["qwen3", "bge"], lambda m, c: 1.0, lambda m, c: 0.0,
        n_eps=config.EPISODES_PER_SEED_CELL, with_recency=True,
    )


def test_check_complete_accepts_the_full_grid_and_refuses_a_short_cell():
    episodes, rows = full_grid()
    run = Run({"sample": None}, episodes, rows)
    check_complete(run)  # 114 cells, 40 episodes per seed and cell, five core arms
    assert len(run.cells()) == 114
    assert run.arms == ["oracle", "random", "recency", "similarity_bge", "similarity_qwen3"]
    short = [e for e in episodes if not (e["episode_id"].endswith("-039") and e["horizon"] == 1024 and e["seed"] == 1003)]
    keep = {(e["seed"], e["episode_id"]) for e in short}
    run2 = Run({"sample": None}, short, [r for r in rows if (r["seed"], r["episode_id"]) in keep])
    with pytest.raises(MissingCellsError):
        check_complete(run2)


def test_check_complete_accepts_bm25_only_as_a_sixth_arm_and_refuses_other_arm_sets():
    episodes, rows = full_grid()
    bm = [dict(r, arm="bm25") for r in rows if r["arm"] == "oracle"]
    check_complete(Run({"sample": None}, episodes, rows + bm))
    no_bge = [r for r in rows if r["arm"] != "similarity_bge"]
    with pytest.raises(ArmSetError):
        check_complete(Run({"sample": None}, episodes, no_bge))
    with pytest.raises(ArmSetError):  # bm25 cannot stand in for a missing core arm
        check_complete(Run({"sample": None}, episodes, no_bge + bm))
    extra = [dict(r, arm="similarity_other") for r in rows if r["arm"] == "similarity_bge"]
    with pytest.raises(ArmSetError):
        check_complete(Run({"sample": None}, episodes, rows + extra))


def test_aggregate_refuses_a_full_run_missing_similarity_bge(tmp_path):
    episodes, rows = full_grid()
    no_bge = [r for r in rows if r["arm"] != "similarity_bge"]
    folder = synth_run.write_run_folder(tmp_path / "run", episodes, no_bge, sample=None)
    with pytest.raises(ArmSetError):
        aggregate(folder, allow_sample=False, resamples=20)
    with pytest.raises(ArmSetError):  # a full run is checked even with --allow-sample
        aggregate(folder, allow_sample=True, resamples=20)
    assert not (folder / "decision.json").exists() and not (folder / "tables").exists()


def test_decision_raises_when_a_needed_cell_is_missing():
    cells = [c for c in synth_run.decision_cells() if not (c[0] == 256 and c[1] == 8)]
    run, _, _ = synth_run.make_run(["a"], cells=cells)
    with pytest.raises(MissingCellsError):
        dec.decide(run, bs.make_rng(), R)


# ------------------------------------------------------------ end to end on a folder
def test_aggregate_writes_tables_figures_decision_and_refuses_sample_and_overwrite(tmp_path):
    run, episodes, rows = synth_run.make_run(["a"], hit=lambda m, c: 0.5 if at_dc(c) else 1.0,
                                             stale=lambda m, c: 0.5 if at_dc(c) else 0.0, sample=2)
    folder = synth_run.write_run_folder(tmp_path / "run", episodes, rows, sample=2)
    with pytest.raises(SampleRefusedError):
        aggregate(folder, allow_sample=False, resamples=50)
    summary = aggregate(folder, allow_sample=True, resamples=50)
    assert summary["decision_model"] == "similarity_a"
    for name in ("main.csv", "gaps.csv", "endpoint.csv", "cost.csv", "covariates.csv"):
        assert (folder / "tables" / name).stat().st_size > 0
    assert sorted(p.name for p in (folder / "figures").glob("*.png")) == [
        "fig1_recall8_by_horizon.png", "fig2_oracle_gap8_by_horizon.png",
        "fig3_harm8_supersession.png", "fig4_kstar_by_horizon.png",
    ]
    d = json.loads((folder / "decision.json").read_text(encoding="utf-8"))
    assert d["sample"] == 2 and set(d["hypotheses"]) == {"decision_model", "other_model"}
    assert set(d["hypotheses"]["decision_model"]["numbers"]) == {"H1", "H2", "H3", "H4"}
    assert d["hypotheses"]["other_model"] is None and d["models_disagree"] == []
    assert set(d["bm25_trigger"]) == {"fired", "rule", "per_model"}
    cost = (folder / "tables" / "cost.csv").read_text(encoding="utf-8").splitlines()
    assert cost[0].startswith("horizon,density,filler_mix,dependency_type,arm,kstar_value")
    header = cost[0].split(",")
    assert "censored_share" in header
    rows = [dict(zip(header, line.split(","))) for line in cost[1:]]
    assert all(0.0 <= float(r["censored_share"]) <= 1.0 for r in rows)

    def pick(arm):
        return next(x for x in rows if x["horizon"] == "1024" and x["density"] == "8" and x["filler_mix"] == "topical"
                    and x["dependency_type"] == "long_range" and x["arm"] == arm)

    # similarity misses half the episodes in the decision cell (k* = 1024 for all 5 seeds); the oracle never does
    assert float(pick("similarity_a")["censored_share"]) == 1.0
    assert float(pick("oracle")["censored_share"]) == 0.0
    with pytest.raises(OutputExistsError):
        aggregate(folder, allow_sample=True, resamples=50)


def test_aggregate_is_deterministic(tmp_path):
    run, episodes, rows = synth_run.make_run(["a"], hit=lambda m, c: 0.7, sample=2)
    a = synth_run.write_run_folder(tmp_path / "x" / "run", episodes, rows)
    b = synth_run.write_run_folder(tmp_path / "y" / "run", episodes, rows)
    aggregate(a, allow_sample=True, resamples=50)
    aggregate(b, allow_sample=True, resamples=50)
    for name in ("decision.json", "tables/main.csv", "tables/gaps.csv", "tables/endpoint.csv", "tables/cost.csv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_kv_bytes_constant():
    assert config.KV_BYTES_PER_TOKEN == 147456


# ------------------------------------------------------------ fix round 2: the noise floor on G (12.9 item 2)
SEED_INDEX = {s: i for i, s in enumerate(synth_run.SEEDS)}


def g_by_seed(gaps, n_eps):
    """hit_by_seed that gives the decision cell the per seed oracle gaps (misses out of n_eps)."""

    def hit_by_seed(m, c, seed):
        return 1.0 - round(gaps[SEED_INDEX[seed]] * n_eps) / n_eps if at_dc(c) else 1.0

    return hit_by_seed


def decide_by_seed(gaps, n_eps):
    run, _, _ = synth_run.make_run(["a"], n_eps=n_eps, hit_by_seed=g_by_seed(gaps, n_eps))
    return dec.decide(run, bs.make_rng(), R)


def test_clears_noise_floor_needs_the_value_above_0_02_and_above_the_seed_spread():
    assert dec.clears_noise_floor({"value": 0.25, "seed_spread": 0.05}) is True
    assert dec.clears_noise_floor({"value": 0.25, "seed_spread": 0.30}) is False
    assert dec.clears_noise_floor({"value": 0.25, "seed_spread": 0.25}) is False  # equal to the spread
    assert dec.clears_noise_floor({"value": 0.02, "seed_spread": 0.0}) is False  # equal to the floor
    assert dec.clears_noise_floor({"value": 0.0201, "seed_spread": 0.0}) is True


def test_branch_function_third_branch_needs_the_floor():
    assert dec.section9_branch(0.25, 0.15, 0.35, clears_floor=True) == dec.BRANCH_REAL
    assert dec.section9_branch(0.25, 0.15, 0.35, clears_floor=False) == dec.BRANCH_WEAK
    # at or below 0.05 the first branch's own interval rule applies, whatever the flag; its fallback is the middle branch
    assert dec.section9_branch(0.04, -0.01, 0.08, clears_floor=False) == dec.BRANCH_NULL
    assert dec.section9_branch(0.04, -0.02, 0.12, clears_floor=False) == dec.BRANCH_WEAK
    assert dec.section9_branch(0.3, 0.2, 0.4) == dec.BRANCH_REAL  # the flag defaults to cleared


def test_g_with_an_interval_above_0_10_but_a_seed_spread_larger_than_g_takes_the_middle_branch():
    out = decide_by_seed([0.1, 0.4, 0.2, 0.4, 0.2], 10)  # G 0.26, per seed gaps 0.1 to 0.4
    g = out["G"]["similarity_a"]["topical"]
    assert g["value"] == pytest.approx(0.26) and g["seed_spread"] == pytest.approx(0.3)
    assert g["lo"] > config.G_REFERENCE  # the interval alone would have said real
    assert g["clears_noise_floor"] is False and out["clears_noise_floor"] is False
    assert out["branch"] == dec.BRANCH_WEAK
    assert all(v["clears_noise_floor"] is False for v in out["G"]["similarity_a"]["per_type_topical"].values())
    assert out["G"]["similarity_a"]["diffuse"]["clears_noise_floor"] is False  # diffuse G is 0
    # the bm25 trigger keeps its own 12.5 definition (G above 0.20, interval excluding 0.10)
    assert out["bm25_trigger"]["fired"] is True


def test_g_with_a_small_seed_spread_takes_the_third_branch():
    out = decide_by_seed([0.30, 0.30, 0.30, 0.30, 0.35], 20)  # G 0.31, seed spread 0.05
    g = out["G"]["similarity_a"]["topical"]
    assert g["value"] == pytest.approx(0.31) and g["seed_spread"] == pytest.approx(0.05)
    assert g["clears_noise_floor"] is True and g["lo"] > config.G_REFERENCE
    assert out["branch"] == dec.BRANCH_REAL
    assert all(v["clears_noise_floor"] is True for v in out["G"]["similarity_a"]["per_type_topical"].values())
    assert all(v["clears_noise_floor"] is True for v in out["hypotheses"]["decision_model"]["numbers"]["H2"]["gap_by_type"].values())


# ------------------------------------------------------------ fix round 2: bm25 draws kept apart (12.9 item 3)
def _read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_a_bm25_second_pass_changes_no_non_bm25_number_in_any_table_or_in_decision_json(tmp_path):
    run, episodes, rows = synth_run.make_run(["a"], hit=lambda m, c: 0.7, stale=lambda m, c: 0.5 if at_dc(c) else 0.0, sample=2)
    bm25_rows = [dict(r, arm="bm25") for r in rows if r["arm"] == "similarity_a"]
    a = synth_run.write_run_folder(tmp_path / "without" / "run", episodes, rows)
    b = synth_run.write_run_folder(tmp_path / "with" / "run", episodes, rows)
    with open(b / "per_query_bm25.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in sorted(bm25_rows, key=lambda r: (r["seed"], r["episode_id"])):
            f.write(json.dumps(r, sort_keys=True) + "\n")
    aggregate(a, allow_sample=True, resamples=60)
    aggregate(b, allow_sample=True, resamples=60)
    for name, col in (("main", "arm"), ("gaps", "model"), ("endpoint", "arm"), ("cost", "arm")):
        ra, rb = _read_csv(a / "tables" / f"{name}.csv"), _read_csv(b / "tables" / f"{name}.csv")
        assert any(r[col] == "bm25" for r in rb) and not any(r[col] == "bm25" for r in ra), name
        assert [r for r in rb if r[col] != "bm25"] == ra, name
    da = json.loads((a / "decision.json").read_text(encoding="utf-8"))
    db = json.loads((b / "decision.json").read_text(encoding="utf-8"))
    assert da.pop("bm25_included_in_tables") is False and db.pop("bm25_included_in_tables") is True
    assert da == db
    assert "bm25" not in db["hypotheses"]["decision_model"]["numbers"]["H3"]["stale_above_fresh_by_arm"]


def test_bm25_groups_draw_from_their_own_generator_seeded_20261127():
    assert config.BOOTSTRAP_SEED_BM25 == 20261127 and config.BOOTSTRAP_SEED == 20261126
    run, _, _ = synth_run.make_run(["a"], hit=lambda m, c: 0.7, sample=2)
    # the bm25 draw stream is the same whatever the main generator did before
    from lam_analysis import tables

    r1, r2 = bs.make_rng(), bs.make_rng(5)
    r2.integers(0, 10, size=1000)
    bm = bs.make_rng(config.BOOTSTRAP_SEED_BM25)
    assert tables._rng_for("bm25", r1, bm) is bm and tables._rng_for("similarity_a", r1, bm) is r1
    assert tables._rng_for("bm25", r2, bm) is bm


# ------------------------------------------------------------ fix round 2: a .partial folder is refused (M3)
def test_aggregate_and_load_refuse_a_partial_run_folder(tmp_path):
    run, episodes, rows = synth_run.make_run(["a"], hit=lambda m, c: 0.7, sample=2)
    folder = synth_run.write_run_folder(tmp_path / "stageA_x_deadbeef.partial", episodes, rows)
    with pytest.raises(PartialRunError):
        aggregate(folder, allow_sample=True, resamples=20)
    from lam_analysis.load import load_run

    with pytest.raises(PartialRunError):
        load_run(folder)
    assert not (folder / "decision.json").exists() and not (folder / "tables").exists()
