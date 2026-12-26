"""CSV tables. Every table is built from a Run and one shared Generator, in a fixed draw order.

Draw order of the main generator (default_rng(20261126); documented, PROTOCOL 12.5 and the spec).
Every bm25 group is skipped here: PROTOCOL 12.9 item 3 gives bm25 its own generator
(default_rng(20261127)), drawn in the same table order, so a second pass never moves a draw behind
any other arm.
  1. main.csv, groups sorted by (cell, arm, metric, k), arms other than bm25
  2. gaps.csv, groups sorted by (cell, model, k)
  3. endpoint.csv, sorted by (arm, filler_mix, density, type), the averages after the types
  4. cost.csv, sorted by (cell, arm); the censored_share column uses no draws
  5. decision.json (see decision.py): H1 to H4 for the decision model, then for the other model
The bm25 generator: main.csv bm25 rows, gaps.csv, endpoint.csv, cost.csv, in that table order.
The covariates table uses no draws.
"""

import csv
from pathlib import Path

import numpy as np

from lam_harness import config

from . import bootstrap as bs

CELL_FIELDS = ["horizon", "density", "filler_mix", "dependency_type"]


def _bm25_rng(rng_bm25):
    return rng_bm25 if rng_bm25 is not None else bs.make_rng(config.BOOTSTRAP_SEED_BM25)


def _rng_for(arm, rng, rng_bm25):
    return rng_bm25 if arm == config.ARM_BM25 else rng


def arm_order(run):
    main = [a for a in run.arms if a != config.ARM_BM25]
    return main + ([config.ARM_BM25] if config.ARM_BM25 in run.arms else [])


def _fmt(x):
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    return x


def write_csv(path, fieldnames, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n", extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in fieldnames})


def _seed_cols(run):
    return [f"seed_{s}" for s in run.seeds]


def _stat_row(run, summary, prefix=""):
    row = {
        f"{prefix}value": summary["value"],
        f"{prefix}lo": summary["lo"],
        f"{prefix}hi": summary["hi"],
        f"{prefix}seed_spread": summary["seed_spread"],
        f"{prefix}seed_sd": summary["seed_sd"],
    }
    for s, v in zip(run.seeds, summary["seed_values"]):
        row[f"{prefix}seed_{s}"] = v
    return row


def _cell_row(cell):
    return dict(zip(CELL_FIELDS, cell))


# ---------------------------------------------------------------- main
def main_groups(run, arms):
    groups = []
    for cell in run.cells():
        for arm in arms:
            if not run.has(cell, arm):
                continue
            for k in run.ks(cell):
                groups.append((cell, arm, "recall", k))
                groups.append((cell, arm, "sufficiency", k))
                if run.get(cell, arm, "harm", k) is not None:
                    groups.append((cell, arm, "harm", k))
            if run.get(cell, arm, "stale") is not None:
                groups.append((cell, arm, "stale_above_fresh", 0))
    groups.sort(key=lambda g: (g[0], g[1], g[2], g[3]))
    return groups


def build_main(run, rng, resamples, rng_bm25=None):
    rows = []
    rng_bm25 = _bm25_rng(rng_bm25)
    non_bm25 = [a for a in arm_order(run) if a != config.ARM_BM25]
    for arms, gen in ((non_bm25, rng), ([config.ARM_BM25] if config.ARM_BM25 in run.arms else [], rng_bm25)):
        for cell, arm, metric, k in main_groups(run, arms):
            if metric == "stale_above_fresh":
                data = run.get(cell, arm, "stale")
            else:
                data = run.get(cell, arm, metric, k)
            summary = bs.summarise(bs.est(gen, data, bs.mean_reducer, resamples))
            row = _cell_row(cell)
            row.update(arm=arm, metric=metric, k=k if metric != "stale_above_fresh" else "", n_episodes=summary["n_episodes"])
            row.update(_stat_row(run, summary))
            rows.append(row)
    return rows


def main_fields(run):
    return CELL_FIELDS + ["arm", "metric", "k", "value", "lo", "hi", "seed_spread", "seed_sd"] + _seed_cols(run) + ["n_episodes"]


# ---------------------------------------------------------------- gaps
def build_gaps(run, rng, resamples, rng_bm25=None):
    rng_bm25 = _bm25_rng(rng_bm25)
    models = sorted(a for a in run.arms if a.startswith(config.ARM_SIMILARITY_PREFIX)) + (
        [config.ARM_BM25] if config.ARM_BM25 in run.arms else []
    )
    rows = []
    for cell in run.cells():
        for model in models:
            if not run.has(cell, model):
                continue
            for k in run.ks(cell):
                gen = _rng_for(model, rng, rng_bm25)
                summary = bs.summarise(bs.est(gen, run.gap(cell, model, k), bs.mean_reducer, resamples))
                row = _cell_row(cell)
                row.update(model=model, metric="oracle_gap", k=k, n_episodes=summary["n_episodes"])
                row.update(_stat_row(run, summary))
                rows.append(row)
    return rows


def gaps_fields(run):
    return CELL_FIELDS + ["model", "metric", "k", "value", "lo", "hi", "seed_spread", "seed_sd"] + _seed_cols(run) + ["n_episodes"]


# ---------------------------------------------------------------- endpoint
AVG_ALL = "AVG_ALL_TYPES"
AVG_COMMON = "AVG_TYPES_FEASIBLE_AT_HORIZON_16"


def build_endpoint(run, rng, resamples, rng_bm25=None):
    rows = []
    k = config.DECISION_K
    rng_bm25 = _bm25_rng(rng_bm25)
    for arm in arm_order(run):
        gen = _rng_for(arm, rng, rng_bm25)
        for mix in config.FILLER_MIXES:
            for density in config.DENSITIES:
                type_ests = {}
                for typ in config.DEPENDENCY_TYPES:
                    hs = run.horizons_present(density, mix, typ)
                    if config.LONG_HORIZON not in hs or len(hs) < 2 or not run.has((hs[0], density, mix, typ), arm):
                        continue
                    short = hs[0]
                    e_short = bs.est(gen, run.get((short, density, mix, typ), arm, "recall", k), bs.mean_reducer, resamples)
                    e_long = bs.est(gen, run.get((config.LONG_HORIZON, density, mix, typ), arm, "recall", k), bs.mean_reducer, resamples)
                    type_ests[typ] = (short, bs.est_diff(e_short, e_long))
                    row = {"arm": arm, "filler_mix": mix, "density": density, "dependency_type": typ,
                           "short_horizon": short, "long_horizon": config.LONG_HORIZON,
                           "n_episodes": type_ests[typ][1].n}
                    row.update(_stat_row(run, bs.summarise(type_ests[typ][1])))
                    rows.append(row)
                groups = [(AVG_ALL, list(type_ests))]
                groups.append((AVG_COMMON, [t for t, (s, _) in type_ests.items() if s == config.HORIZONS[0]]))
                for label, members in groups:
                    if not members:
                        continue
                    avg = bs.est_mean([type_ests[t][1] for t in members])
                    row = {"arm": arm, "filler_mix": mix, "density": density, "dependency_type": label,
                           "short_horizon": "per_type" if label == AVG_ALL else config.HORIZONS[0],
                           "long_horizon": config.LONG_HORIZON, "n_episodes": avg.n}
                    row.update(_stat_row(run, bs.summarise(avg)))
                    rows.append(row)
    return rows


def endpoint_fields(run):
    return (["arm", "filler_mix", "density", "dependency_type", "short_horizon", "long_horizon",
             "value", "lo", "hi", "seed_spread", "seed_sd"] + _seed_cols(run) + ["n_episodes"])


# ---------------------------------------------------------------- cost
def censored_share(kstar_seed_values, horizon):
    """PROTOCOL 12.8: the share of the per seed k* values that equal the horizon (k* is capped there)."""
    return float(np.mean([1.0 if v == horizon else 0.0 for v in kstar_seed_values]))


def build_cost(run, rng, resamples, rng_bm25=None):
    rows = []
    kstar = bs.kstar_reducer()
    rng_bm25 = _bm25_rng(rng_bm25)
    for cell in run.cells():
        tokens = run.mean_item_tokens(cell)
        for arm in arm_order(run):
            if not run.has(cell, arm):
                continue
            summary = bs.summarise(bs.est(_rng_for(arm, rng, rng_bm25), run.get(cell, arm, "last_rank"), kstar, resamples))
            row = _cell_row(cell)
            row.update(arm=arm, n_episodes=summary["n_episodes"], mean_item_tokens=tokens)
            row.update(_stat_row(run, summary, prefix="kstar_"))
            row["censored_share"] = censored_share(summary["seed_values"], cell[0])
            for src, dst in (("value", "token_cost"), ("lo", "token_cost_lo"), ("hi", "token_cost_hi")):
                row[dst] = summary[src] * tokens
            for src, dst in (("value", "kv_bytes"), ("lo", "kv_bytes_lo"), ("hi", "kv_bytes_hi")):
                row[dst] = summary[src] * tokens * config.KV_BYTES_PER_TOKEN
            rows.append(row)
    return rows


def cost_fields(run):
    return (CELL_FIELDS + ["arm", "kstar_value", "kstar_lo", "kstar_hi", "kstar_seed_spread", "kstar_seed_sd"]
            + [f"kstar_seed_{s}" for s in run.seeds]
            + ["censored_share", "mean_item_tokens", "token_cost", "token_cost_lo", "token_cost_hi",
               "kv_bytes", "kv_bytes_lo", "kv_bytes_hi", "n_episodes"])


# ---------------------------------------------------------------- covariates
def build_covariates(run):
    """Per cell: the mean of the per seed means of each overlap covariate, skipping nulls."""
    rows = []
    names = ["overlap_required_mean", "overlap_distractor_mean", "overlap_filler_mean"]
    for cell in run.cells():
        eps = run.episode_rows(cell)
        row = _cell_row(cell)
        for name in names:
            per_seed = {}
            for e in eps:
                if e.get(name) is not None:
                    per_seed.setdefault(e["seed"], []).append(e[name])
            n = sum(len(v) for v in per_seed.values())
            row[name] = float(np.mean([np.mean(v) for _, v in sorted(per_seed.items())])) if per_seed else ""
            row["n_" + name] = n
        row["n_episodes"] = len(eps)
        rows.append(row)
    return rows


def covariates_fields():
    names = ["overlap_required_mean", "overlap_distractor_mean", "overlap_filler_mean"]
    return CELL_FIELDS + names + ["n_" + n for n in names] + ["n_episodes"]


def write_all(out_dir, run, main_rows, gap_rows, endpoint_rows, cost_rows, cov_rows):
    out = Path(out_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "main.csv", main_fields(run), main_rows)
    write_csv(out / "gaps.csv", gaps_fields(run), gap_rows)
    write_csv(out / "endpoint.csv", endpoint_fields(run), endpoint_rows)
    write_csv(out / "cost.csv", cost_fields(run), cost_rows)
    write_csv(out / "covariates.csv", covariates_fields(), cov_rows)
    return out
