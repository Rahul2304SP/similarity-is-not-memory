"""G per model, the decision model, the Section 9 branch, the bm25 trigger and H1 to H4.

PROTOCOL 12.6 and 12.8. Every hypothesis is judged in the decision cell family (filler mix
topical) for BOTH embedding models. The decision model's verdicts are the ones that count; the
other model's are reported beside them and any disagreement is listed in models_disagree.
A difference counts only if it exceeds the 0.02 noise floor, its interval excludes zero, and it
is larger than the seed spread. The seed spread of a difference is the maximum minus the minimum
of the five per seed values of that difference (bootstrap.seed_spread_of_difference).

Clarification 12.9 (fix round 2):
  * H3 is judged against the chance rate |H| / (|H| + 1) per episode, computed from the stored
    number of stale items, not against the realised draw of the random arm. The realised random
    difference is reported under its own key and does not decide;
  * G and every per type gap carry clears_noise_floor (value above 0.02 and above the seed spread).
    A G that does not clear it cannot take the real branch of Section 9;
  * bm25 never enters decide() apart from the trigger: its bootstrap groups use their own generator.

Amendment 1b (PROTOCOL 12.8):
  * Section 9 has three branches only: G at or below 0.05 whose interval excludes 0.10 is the
    null branch, G above 0.20 whose interval excludes 0.10 is the real branch, everything else
    is the middle (weak signal) branch.
  * H3 is judged on the per episode paired difference stale_above_fresh(similarity) (true as 1,
    false as 0) minus the baseline, which 12.9 item 1 fixes as the chance rate (see above).
    harm@8 against random is reported under its own key and does not decide.
  * H4 steps need at least max(1, 0.10 x lower value) items on top of the counting rule, and the
    share of per seed, per type k* values equal to the horizon is reported per horizon; if it is
    above 0.5 at horizon 1024 the verdict is survives_censored.

Judgement calls the protocol does not settle (also in BUILD_REPORT.md):
  * H1 uses paired per episode gaps: endpoint(similarity) - endpoint(oracle) equals
    gap(horizon 1024) - gap(shortest horizon), with independent resamples for the two horizons;
  * the "lower value" of an H4 step is the type averaged k* at the lower horizon.
"""

import numpy as np

from lam_harness import config
from lam_harness.errors import MissingCellsError

from . import bootstrap as bs

BRANCH_NULL = "G_at_or_below_0.05_interval_excludes_0.10"
BRANCH_WEAK = "G_between_0.05_and_0.20"
BRANCH_REAL = "G_above_0.20_interval_excludes_0.10"

ACTIONS = {
    BRANCH_NULL: "Do not abandon on this alone: run a reduced Stage B of 50 episodes as confirmation, then write up the null.",
    BRANCH_WEAK: "Report it. Proceed to Stage B only if the per type breakdown shows a large gap on at least one type.",
    BRANCH_REAL: "Proceed to Stage B and use the per type breakdown to decide what the controller may condition on.",
}

VERDICT_SURVIVES = "survives"
VERDICT_CENSORED = "survives_censored"
VERDICT_FAILS = "fails"
H4_RELATIVE_STEP = 0.10  # PROTOCOL 12.8 item 3: a step must be at least 10 percent of the lower value
H4_MIN_STEP_ITEMS = 1.0  # and at least one item
H4_CENSORED_SHARE_LIMIT = 0.5


def clears_noise_floor(summary):
    """PROTOCOL 12.9 item 2: the value exceeds the 0.02 noise floor and its own seed spread."""
    return bool(summary["value"] > config.NOISE_FLOOR and summary["value"] > summary["seed_spread"])


def with_floor_flag(summary):
    out = dict(summary)
    out["clears_noise_floor"] = clears_noise_floor(summary)
    return out


def section9_branch(g, lo, hi, clears_floor=True):
    """PROTOCOL 9 with 12.8 item 1 and 12.9 item 2.

    A strong conclusion in either direction needs its interval condition. The real branch also needs
    G to clear the noise floor; a G that does not clear it and is above 0.05 takes the middle branch,
    and at or below 0.05 the null branch's own interval rule applies (with the 12.8 fallback).
    """
    if g > config.G_HIGH and lo > config.G_REFERENCE and clears_floor:
        return BRANCH_REAL
    if g <= config.G_LOW and hi < config.G_REFERENCE:
        return BRANCH_NULL
    return BRANCH_WEAK


def bm25_trigger_fires(g, lo):
    """G above 0.20 with its interval excluding 0.10."""
    return bool(g > config.G_HIGH and lo > config.G_REFERENCE)


def counts_as_difference(summary):
    """PROTOCOL 12.6: exceeds the noise floor, interval excludes zero, larger than the seed spread."""
    return bool(
        summary["value"] > config.NOISE_FLOOR
        and summary["lo"] > 0.0
        and summary["value"] > summary["seed_spread"]
    )


def _judged(summary):
    out = dict(summary)
    out["counts"] = counts_as_difference(summary)
    return out


def similarity_arms(run):
    return sorted(a for a in run.arms if a.startswith(config.ARM_SIMILARITY_PREFIX))


def _types_or_raise(run, horizon, density, mix):
    types = run.types_present(horizon, density, mix)
    if not types:
        raise MissingCellsError(f"expected cells for horizon {horizon} density {density} mix {mix}, found none")
    return types


def _gap_ests(run, rng, arm, mix, horizon, density, k, resamples):
    types = _types_or_raise(run, horizon, density, mix)
    return {t: bs.est(rng, run.gap((horizon, density, mix, t), arm, k), bs.mean_reducer, resamples) for t in types}


def g_for(run, rng, arm, mix, resamples):
    """oracle_gap@8 at the decision horizon and density, type average, plus the per type estimates."""
    per_type = _gap_ests(run, rng, arm, mix, config.DECISION_HORIZON, config.DECISION_DENSITY, config.DECISION_K, resamples)
    return bs.est_mean(list(per_type.values())), per_type


def signs_differ(a, b):
    """Fix round 2 M5: one value above 0 and the other below 0. A value of exactly 0 has no sign."""
    return bool((a > 0 and b < 0) or (a < 0 and b > 0))


def decide(run, rng, resamples=config.BOOTSTRAP_RESAMPLES):
    """Return the full decision dictionary (JSON friendly)."""
    models = similarity_arms(run)
    if not models:
        raise MissingCellsError("expected at least one similarity arm in the run folder, found none")
    if len(models) > 2:
        raise MissingCellsError(f"expected one or two similarity arms (decision model and other model), found {models}")
    G = {}
    per_type_topical = {}
    for arm in models:
        g_top, pt = g_for(run, rng, arm, config.DECISION_MIX, resamples)
        per_type_topical[arm] = pt
        entry = {"topical": with_floor_flag(bs.summarise(g_top))}
        entry["per_type_topical"] = {t: with_floor_flag(bs.summarise(e)) for t, e in sorted(pt.items())}
        if any(run.has((config.DECISION_HORIZON, config.DECISION_DENSITY, config.DIFFUSE_MIX, t)) for t in config.DEPENDENCY_TYPES):
            g_dif, _ = g_for(run, rng, arm, config.DIFFUSE_MIX, resamples)
            entry["diffuse"] = with_floor_flag(bs.summarise(g_dif))
            entry["sign_differs_between_mixes"] = signs_differ(entry["topical"]["value"], entry["diffuse"]["value"])
        else:
            entry["diffuse"] = None
            entry["sign_differs_between_mixes"] = None
        G[arm] = entry

    decision_model = min(models, key=lambda a: (G[a]["topical"]["value"], a))
    other = [a for a in models if a != decision_model]
    other_model = other[0] if other else None
    gm = G[decision_model]["topical"]
    branch = section9_branch(gm["value"], gm["lo"], gm["hi"], gm["clears_noise_floor"])
    per_model_trigger = {a: bm25_trigger_fires(G[a]["topical"]["value"], G[a]["topical"]["lo"]) for a in models}

    # the decision model first, then the other model: the draw order is part of the record
    judged = {"decision_model": _judge_model(run, rng, decision_model, per_type_topical[decision_model], resamples)}
    judged["other_model"] = (
        _judge_model(run, rng, other_model, per_type_topical[other_model], resamples) if other_model is not None else None
    )
    disagree = []
    if other_model is not None:
        va, vb = judged["decision_model"]["verdicts"], judged["other_model"]["verdicts"]
        disagree = [h for h in sorted(va) if va[h] != vb[h]]

    out = {
        "analysis_notes": "all intervals are 95 percent percentile bootstrap intervals; see tables for per cell values",
        "G": G,
        "decision_model": decision_model,
        "decision_model_rule": "the model with the smaller G (PROTOCOL 12.5)",
        "other_model": other_model,
        "branch": branch,
        "clears_noise_floor": gm["clears_noise_floor"],
        "action": ACTIONS[branch],
        "sign_differs_between_mixes": G[decision_model]["sign_differs_between_mixes"],
        "bm25_trigger": {
            "fired": bool(any(per_model_trigger.values())),
            "rule": "G above 0.20 with its interval excluding 0.10, for either embedding model",
            "per_model": per_model_trigger,
        },
        "hypotheses": judged,
        "models_disagree": disagree,
        "models_disagree_note": (
            "hypotheses whose verdict differs between the decision model and the other model; "
            "PROTOCOL 12.8 item 4 requires any disagreement in the first paragraph of FINDINGS.md"
            if other_model is not None
            else "only one similarity arm in this run, so there is nothing to compare"
        ),
    }
    return out


def _judge_model(run, rng, model, gap_per_type, resamples):
    numbers = hypotheses(run, rng, model, gap_per_type, resamples)
    return {
        "model": model,
        "verdicts": {h: numbers[h]["verdict"] for h in sorted(numbers)},
        "numbers": numbers,
    }


def _verdict(survives):
    return VERDICT_SURVIVES if survives else VERDICT_FAILS


def h4_step_judged(summary, lower_value):
    """PROTOCOL 12.8 item 3: at least max(1, 0.10 x lower value) items, interval above zero, larger than seed spread."""
    out = dict(summary)
    floor_items = max(H4_MIN_STEP_ITEMS, H4_RELATIVE_STEP * lower_value)
    out["lower_value"] = float(lower_value)
    out["min_items_required"] = float(floor_items)
    out["counts"] = bool(
        summary["value"] >= floor_items - 1e-12
        and summary["lo"] > 0.0
        and summary["value"] > summary["seed_spread"]
    )
    return out


def censored_share_at(run, model, horizon, density, mix):
    """Share of the per seed, per type k* values that equal the horizon (k* is capped there)."""
    kstar = bs.kstar_reducer()
    values = []
    for t in _types_or_raise(run, horizon, density, mix):
        values += list(bs.seed_values(run.get((horizon, density, mix, t), model, "last_rank"), kstar))
    return float(np.mean([1.0 if v == horizon else 0.0 for v in values])), len(values)


def hypotheses(run, rng, model, gap_per_type, resamples):
    mix = config.DECISION_MIX
    k = config.DECISION_K
    H = {}

    # H1: similarity's primary endpoint larger than the oracle's, density 2 and 8.
    h1 = {"criteria": "endpoint(similarity) - endpoint(oracle) counts at density 2 and at density 8", "by_density": {}}
    ok = True
    for density in config.H1_DENSITIES:
        per_type = {}
        for t in config.DEPENDENCY_TYPES:
            hs = run.horizons_present(density, mix, t)
            if config.LONG_HORIZON not in hs or not hs:
                continue
            short = hs[0]
            if short == config.LONG_HORIZON:
                continue
            g_long = bs.est(rng, run.gap((config.LONG_HORIZON, density, mix, t), model, k), bs.mean_reducer, resamples)
            g_short = bs.est(rng, run.gap((short, density, mix, t), model, k), bs.mean_reducer, resamples)
            per_type[t] = (short, bs.est_diff(g_long, g_short))
        if not per_type:
            raise MissingCellsError(f"expected cells for the H1 endpoint at density {density}, found none")
        avg = bs.est_mean([e for _, e in per_type.values()])
        j = _judged(bs.summarise(avg))
        h1["by_density"][str(density)] = {
            "average_over_types": j,
            "per_type": {t: dict(bs.summarise(e), short_horizon=s) for t, (s, e) in sorted(per_type.items())},
        }
        ok = ok and j["counts"]
    h1["survives"] = bool(ok)
    h1["verdict"] = _verdict(ok)
    H["H1"] = h1

    # H2: oracle_gap@8 for supersession and indirection each exceed long_range, decision cell.
    gaps = gap_per_type
    h2 = {"criteria": "oracle_gap@8 of supersession and of indirection each exceed long_range, in the decision cell"}
    if not all(t in gaps for t in ("long_range", "supersession", "indirection")):
        raise MissingCellsError("expected long_range, supersession and indirection in the decision cell for H2")
    d_ss = _judged(bs.summarise(bs.est_diff(gaps["supersession"], gaps["long_range"])))
    d_in = _judged(bs.summarise(bs.est_diff(gaps["indirection"], gaps["long_range"])))
    h2["supersession_minus_long_range"] = d_ss
    h2["indirection_minus_long_range"] = d_in
    h2["gap_by_type"] = {t: with_floor_flag(bs.summarise(e)) for t, e in sorted(gaps.items())}
    h2["survives"] = bool(d_ss["counts"] and d_in["counts"])
    h2["verdict"] = _verdict(h2["survives"])
    H["H2"] = h2

    # H3 (PROTOCOL 12.8 item 2 and 12.9 item 1): similarity prefers the stale item. Criterion: the per
    # episode paired difference stale_above_fresh(similarity) (0 or 1) minus the chance rate
    # |H| / (|H| + 1), decision cell, supersession. The realised random arm and harm@8 are reported, not deciding.
    cell = (config.DECISION_HORIZON, config.DECISION_DENSITY, mix, config.HARM_TYPE)
    sim = run.get(cell, model, "stale")
    chance = run.get(cell, model, "chance_stale")
    if sim is None or chance is None:
        raise MissingCellsError(f"expected stale_above_fresh values in cell {cell}, found none")
    stale_diff = _judged(bs.summarise(bs.est(rng, bs.paired_diff(sim, chance), bs.mean_reducer, resamples)))
    stale_diff["deciding"] = True
    stale_diff["baseline"] = "chance rate |H| / (|H| + 1) per episode"
    pd_random = run.paired_diff(cell, model, config.ARM_RANDOM, "stale")
    if pd_random is None:
        raise MissingCellsError(f"expected stale_above_fresh values for the random arm in cell {cell}, found none")
    random_diff = _judged(bs.summarise(bs.est(rng, pd_random, bs.mean_reducer, resamples)))
    random_diff["deciding"] = False
    pd_harm = run.paired_diff(cell, model, config.ARM_RANDOM, "harm", k)
    if pd_harm is None:
        raise MissingCellsError(f"expected harm values in cell {cell}, found none")
    harm_diff = bs.summarise(bs.est(rng, pd_harm, bs.mean_reducer, resamples))
    harm_diff["deciding"] = False
    chance_rate = bs.summarise(bs.est(rng, chance, bs.mean_reducer, resamples))
    stale = {}
    for arm in sorted(run.arms):
        if arm == config.ARM_BM25:
            continue  # PROTOCOL 12.9 item 3: decide() ignores bm25
        sv = run.get(cell, arm, "stale")
        if sv is not None:
            stale[arm] = bs.summarise(bs.est(rng, sv, bs.mean_reducer, resamples))
    h3 = {
        "criteria": (
            "stale_above_fresh(similarity) minus the chance rate |H| / (|H| + 1), paired per episode, "
            "on supersession in the decision cell, counts"
        ),
        "stale_above_fresh_difference": stale_diff,
        "chance_rate": chance_rate,
        "random_realised_stale_difference_not_deciding": random_diff,
        "harm_at_8_difference_not_deciding": harm_diff,
        "stale_above_fresh_by_arm": stale,
        "survives": bool(stale_diff["counts"]),
    }
    h3["verdict"] = _verdict(h3["survives"])
    H["H3"] = h3

    # H4 (PROTOCOL 12.8 item 3): similarity k* at density 8 averaged over types rises at each step,
    # with an item floor, and flagged when censored at the horizon.
    kstar = bs.kstar_reducer()
    avgs = {}
    for horizon in config.H4_HORIZONS:
        types = _types_or_raise(run, horizon, config.H4_DENSITY, mix)
        avgs[horizon] = bs.est_mean(
            [bs.est(rng, run.get((horizon, config.H4_DENSITY, mix, t), model, "last_rank"), kstar, resamples) for t in types]
        )
    hs = list(config.H4_HORIZONS)
    steps = {}
    ok = True
    for a, b in zip(hs[:-1], hs[1:]):
        j = h4_step_judged(bs.summarise(bs.est_diff(avgs[b], avgs[a])), avgs[a].value)
        steps[f"{a}_to_{b}"] = j
        ok = ok and j["counts"]
    censored = {}
    for horizon in hs:
        share, n = censored_share_at(run, model, horizon, config.H4_DENSITY, mix)
        censored[str(horizon)] = {"share": share, "n_values": n}
    top = str(hs[-1])
    if not ok:
        verdict = VERDICT_FAILS
    elif censored[top]["share"] > H4_CENSORED_SHARE_LIMIT:
        verdict = VERDICT_CENSORED
    else:
        verdict = VERDICT_SURVIVES
    H["H4"] = {
        "criteria": (
            "k* (type average, density 8) rises at each step 64 to 256 to 1024; each step is at least "
            "max(1, 0.10 x lower value) items, has an interval above 0 and exceeds its seed spread; "
            "survives_censored when over half of the per seed, per type k* values at 1024 equal 1024"
        ),
        "kstar_by_horizon": {str(h): bs.summarise(avgs[h]) for h in hs},
        "steps": steps,
        "censored_share_by_horizon": censored,
        "survives": bool(ok),
        "verdict": verdict,
    }
    return H
