"""Synthetic per query rows for the analysis tests. Every episode has one required item."""

import json
from pathlib import Path

from lam_analysis.load import Run, recompute
from lam_harness import config

SEEDS = (1001, 1002, 1003, 1004, 1005)
TYPES = config.DEPENDENCY_TYPES


def decision_cells(diffuse=True):
    """The cells the decision needs: topical densities 2 and 8 at every horizon, plus diffuse at 1024 density 8."""
    cells = []
    for h in config.HORIZONS:
        for d in (2, 8):
            for t in TYPES:
                if (h, d, "topical", t) not in config.INFEASIBLE_CELLS:
                    cells.append((h, d, "topical", t))
    if diffuse:
        cells += [(1024, 8, "diffuse", t) for t in TYPES]
    return sorted(cells)


def build_rows(cells, models, hit, stale, n_eps=10, seeds=SEEDS, harm_top=None, random_stale=None,
               n_harm=2, with_recency=False, hit_by_seed=None):
    """hit(model, cell) and stale(model, cell) are fractions of the n_eps episodes.

    n_harm (1 or 2): the number of stale items |H| of every supersession episode, so the chance rate
    |H| / (|H| + 1) is 0.5 or 2/3. with_recency adds a recency arm (for full grid tests).
    hit_by_seed(model, cell, seed) overrides hit(model, cell) when given (to build a seed spread).

    harm_top(model, cell): fraction of episodes (not stale) where the arm ranks the required item
    first and the harmful items 2 and 3, so harm@8 is high but stale above fresh is false.
    random_stale(cell): fraction of episodes where the random arm ranks a harmful item above the
    required one (stale above fresh true, harm@8 still zero).
    """
    episodes, rows = [], []
    for cell in cells:
        h, d, mix, typ = cell
        for seed in seeds:
            for i in range(n_eps):
                eid = f"syn-{h}-{d}-{mix}-{typ}-{i:03d}"
                episodes.append(
                    {
                        "seed": seed, "episode_id": eid, "horizon": h, "density": d, "filler_mix": mix,
                        "dependency_type": typ, "n_items": h, "item_tokens_sum": 9 * h, "n_required": 1,
                        "overlap_required_mean": 0.5, "overlap_distractor_mean": None, "overlap_filler_mean": 0.1,
                    }
                )
                has_h = typ == "supersession"
                rs_n = round(random_stale(cell) * n_eps) if random_stale else 0
                if has_h and i < rs_n:
                    rand = ([h], [h - 2, h - 1][-n_harm:])
                else:
                    rand = ([h - 2], [h - 1, h][-n_harm:] if has_h else [])
                arms = {"oracle": ([1], [h - 1, h][-n_harm:] if has_h else []), "random": rand}
                if with_recency:
                    arms["recency"] = ([h - 2], [h - 1, h][-n_harm:] if has_h else [])
                for m in models:
                    frac = hit_by_seed(m, cell, seed) if hit_by_seed else hit(m, cell)
                    hit_n = round(frac * n_eps)
                    st_n = round(stale(m, cell) * n_eps)
                    is_stale = has_h and i < st_n
                    if i < hit_n:
                        req = [3] if is_stale else [1]
                    else:
                        req = [h]
                    harm = ([1, 2][:n_harm] if is_stale else [h - 2, h - 1][-n_harm:]) if has_h else []
                    ht_n = round(harm_top(m, cell) * n_eps) if harm_top else 0
                    if has_h and not is_stale and i < ht_n:
                        req, harm = [1], [2, 3][:n_harm]
                    arms[f"similarity_{m}"] = (req, harm)
                for arm, (req, harm) in sorted(arms.items()):
                    w = recompute(h, req, harm)
                    rows.append(
                        {
                            "seed": seed, "episode_id": eid, "arm": arm, "required_ranks": req, "harmful_ranks": harm,
                            "distractor_ranks": [], "last_required_rank": w["last_required_rank"],
                            "recall": w["recall"], "sufficiency": w["sufficiency"], "harm": w["harm"],
                            "stale_above_fresh": w["stale_above_fresh"],
                        }
                    )
    return episodes, rows


def make_run(models=("a",), hit=lambda m, c: 1.0, stale=lambda m, c: 0.0, diffuse=True, cells=None, sample=None,
             harm_top=None, random_stale=None, n_harm=2, n_eps=10, hit_by_seed=None):
    cells = cells if cells is not None else decision_cells(diffuse)
    episodes, rows = build_rows(cells, models, hit, stale, n_eps=n_eps, harm_top=harm_top, random_stale=random_stale,
                                n_harm=n_harm, hit_by_seed=hit_by_seed)
    run = Run({"sample": sample}, episodes, rows)
    return run, episodes, rows


def write_run_folder(root, episodes, rows, sample=2):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "run_config.json").write_text(json.dumps({"sample": sample}), encoding="utf-8")
    for name, data in (("episodes.jsonl", episodes), ("per_query.jsonl", sorted(rows, key=lambda r: (r["seed"], r["episode_id"], r["arm"])))):
        with open(root / name, "w", encoding="utf-8", newline="\n") as f:
            for r in data:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    return root
