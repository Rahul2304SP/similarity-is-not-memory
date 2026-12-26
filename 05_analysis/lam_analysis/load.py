"""Read a run folder and recompute every metric from the stored ranks."""

import json
from pathlib import Path

import numpy as np

from lam_harness import config
from lam_harness.data import check_not_partial, expected_cells
from lam_harness.errors import ArmSetError, MissingCellsError, RecomputeMismatchError

TOL = 1e-12


def _ks(n_items):
    return [k for k in config.KS if k <= n_items]


def recompute(n_items, required_ranks, harmful_ranks):
    """Independent recomputation of the stored per query metrics (does not import the harness metrics)."""
    r = sorted(required_ranks)
    h = sorted(harmful_ranks)
    out = {"recall": {}, "sufficiency": {}, "harm": {} if h else None}
    for k in _ks(n_items):
        out["recall"][str(k)] = sum(1 for x in r if x <= k) / len(r)
        out["sufficiency"][str(k)] = 1.0 if r[-1] <= k else 0.0
        if h:
            out["harm"][str(k)] = sum(1 for x in h if x <= k) / k
    out["last_required_rank"] = r[-1]
    out["stale_above_fresh"] = (h[0] < r[0]) if h else None
    return out


def _read_lines(path):
    with open(path, "r", encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f if line.strip()]


def _check_row(row, ep):
    where = f"seed {row['seed']} episode {row['episode_id']} arm {row['arm']}"
    n = ep["n_items"]
    req, harm = row["required_ranks"], row["harmful_ranks"]
    for name, ranks in (("required_ranks", req), ("harmful_ranks", harm), ("distractor_ranks", row["distractor_ranks"])):
        if ranks != sorted(set(ranks)) or any(not (1 <= x <= n) for x in ranks):
            raise RecomputeMismatchError(f"{where}: expected {name} to be unique ascending ranks in 1..{n}, found {ranks}")
    if len(req) != ep["n_required"]:
        raise RecomputeMismatchError(f"{where}: expected {ep['n_required']} required ranks, found {len(req)}")
    want = recompute(n, req, harm)
    for field in ("recall", "sufficiency", "harm"):
        got = row[field]
        w = want[field]
        if (got is None) != (w is None):
            raise RecomputeMismatchError(f"{where}: expected {field} {w!r}, found {got!r}")
        if w is not None:
            if sorted(got) != sorted(w):
                raise RecomputeMismatchError(f"{where}: expected {field} keys {sorted(w)}, found {sorted(got)}")
            for k in w:
                if abs(got[k] - w[k]) > TOL:
                    raise RecomputeMismatchError(f"{where}: expected {field}@{k} {w[k]!r}, found {got[k]!r}")
    if row["last_required_rank"] != want["last_required_rank"]:
        raise RecomputeMismatchError(
            f"{where}: expected last_required_rank {want['last_required_rank']}, found {row['last_required_rank']}"
        )
    if row["stale_above_fresh"] != want["stale_above_fresh"]:
        raise RecomputeMismatchError(
            f"{where}: expected stale_above_fresh {want['stale_above_fresh']!r}, found {row['stale_above_fresh']!r}"
        )


class Run:
    """A run folder in memory. Arrays are per seed, seeds ascending, episodes sorted by episode_id."""

    def __init__(self, run_config, episode_rows, per_query_rows, verify=True):
        self.config = run_config
        self.sample = run_config.get("sample")
        self.episodes = {(e["seed"], e["episode_id"]): e for e in episode_rows}
        cells = {}
        for row in per_query_rows:
            ep = self.episodes.get((row["seed"], row["episode_id"]))
            if ep is None:
                raise RecomputeMismatchError(
                    f"per_query row for seed {row['seed']} episode {row['episode_id']}: expected an episodes.jsonl row, found none"
                )
            if verify:
                _check_row(row, ep)
            cell = (ep["horizon"], ep["density"], ep["filler_mix"], ep["dependency_type"])
            cells.setdefault(cell, {}).setdefault(row["arm"], {}).setdefault(row["seed"], []).append(row)
        self._cells = {}
        self.arms = set()
        self.seeds = sorted({e["seed"] for e in episode_rows})
        for cell, by_arm in cells.items():
            self._cells[cell] = {}
            for arm, by_seed in by_arm.items():
                self.arms.add(arm)
                self._cells[cell][arm] = {s: self._build(sorted(rows, key=lambda r: r["episode_id"])) for s, rows in by_seed.items()}
        self.arms = sorted(self.arms)
        self._check_alignment()

    @staticmethod
    def _build(rows):
        d = {
            "ids": [r["episode_id"] for r in rows],
            "last": np.array([r["last_required_rank"] for r in rows], dtype=float),
            "recall": {},
            "sufficiency": {},
            "harm": {},
            "stale": None,
        }
        ks = sorted({int(k) for r in rows for k in r["recall"]})
        for k in ks:
            d["recall"][k] = np.array([r["recall"][str(k)] for r in rows], dtype=float)
            d["sufficiency"][k] = np.array([r["sufficiency"][str(k)] for r in rows], dtype=float)
        has_h = [r["harm"] is not None for r in rows]
        if any(has_h):
            if not all(has_h):
                raise RecomputeMismatchError("expected harm to be present for every episode of a cell or none, found a mix")
            for k in ks:
                d["harm"][k] = np.array([r["harm"][str(k)] for r in rows], dtype=float)
            d["stale"] = np.array([1.0 if r["stale_above_fresh"] else 0.0 for r in rows], dtype=float)
            # |H| per episode, for the chance rate |H| / (|H| + 1) (PROTOCOL 12.9 item 1)
            d["n_harm"] = np.array([len(r["harmful_ranks"]) for r in rows], dtype=float)
        return d

    def _check_alignment(self):
        for cell, by_arm in self._cells.items():
            ref = None
            for arm, by_seed in sorted(by_arm.items()):
                ids = {s: d["ids"] for s, d in by_seed.items()}
                if ref is None:
                    ref = ids
                elif ids != ref:
                    raise RecomputeMismatchError(f"cell {cell}: arm {arm} covers different episodes from the other arms")

    # ------------------------------------------------------------ access
    def cells(self):
        return sorted(self._cells)

    def has(self, cell, arm=None):
        return cell in self._cells and (arm is None or arm in self._cells[cell])

    def ks(self, cell):
        arm = next(iter(sorted(self._cells[cell])))
        seed = next(iter(sorted(self._cells[cell][arm])))
        return sorted(self._cells[cell][arm][seed]["recall"])

    def _require(self, cell, arm):
        if cell not in self._cells or arm not in self._cells[cell]:
            raise MissingCellsError(f"expected cell {cell} for arm {arm} in the run folder, found none")
        return self._cells[cell][arm]

    def get(self, cell, arm, metric, k=None):
        """List of per seed numpy arrays, or None when the metric does not exist for the cell (harm without H)."""
        by_seed = self._require(cell, arm)
        out = []
        for s in sorted(by_seed):
            d = by_seed[s]
            if metric == "last_rank":
                out.append(d["last"])
            elif metric == "stale":
                if d["stale"] is None:
                    return None
                out.append(d["stale"])
            elif metric == "chance_stale":
                if d["stale"] is None:
                    return None
                out.append(d["n_harm"] / (d["n_harm"] + 1.0))
            elif metric in ("recall", "sufficiency", "harm"):
                if metric == "harm" and not d["harm"]:
                    return None
                out.append(d[metric][k])
            else:
                raise KeyError(metric)
        return out

    def gap(self, cell, arm, k):
        """Per episode oracle recall minus the arm's recall, per seed."""
        o = self.get(cell, config.ARM_ORACLE, "recall", k)
        a = self.get(cell, arm, "recall", k)
        return [x - y for x, y in zip(o, a)]

    def paired_diff(self, cell, arm_a, arm_b, metric, k=None):
        a = self.get(cell, arm_a, metric, k)
        b = self.get(cell, arm_b, metric, k)
        if a is None or b is None:
            return None
        return [x - y for x, y in zip(a, b)]

    def types_present(self, horizon, density, mix):
        return [t for t in config.DEPENDENCY_TYPES if (horizon, density, mix, t) in self._cells]

    def horizons_present(self, density, mix, typ):
        return sorted(h for (h, d, m, t) in self._cells if d == density and m == mix and t == typ)

    def n_episodes(self, cell):
        arm = next(iter(sorted(self._cells[cell])))
        return sum(len(d["ids"]) for d in self._cells[cell][arm].values())

    def episode_rows(self, cell):
        return [e for (s, _), e in sorted(self.episodes.items())
                if (e["horizon"], e["density"], e["filler_mix"], e["dependency_type"]) == cell]

    def mean_item_tokens(self, cell):
        """Mean tokens per item: per seed total tokens over total items, then the mean of seeds."""
        per_seed = {}
        for e in self.episode_rows(cell):
            t, n = per_seed.get(e["seed"], (0, 0))
            per_seed[e["seed"]] = (t + e["item_tokens_sum"], n + e["n_items"])
        return float(np.mean([t / n for t, n in per_seed.values()]))

    def seed_episode_counts(self, cell):
        arm = next(iter(sorted(self._cells[cell])))
        return {s: len(d["ids"]) for s, d in sorted(self._cells[cell][arm].items())}


def load_run(run_dir, verify=True):
    run_dir = Path(run_dir)
    check_not_partial(run_dir)
    with open(run_dir / "run_config.json", "r", encoding="utf-8") as f:
        run_config = json.load(f)
    episode_rows = _read_lines(run_dir / "episodes.jsonl")
    rows = _read_lines(run_dir / "per_query.jsonl")
    extra = run_dir / "per_query_bm25.jsonl"
    if extra.is_file():
        rows = rows + _read_lines(extra)
    return Run(run_config, episode_rows, rows, verify=verify)


def check_complete(run):
    """Every cell of the grid except the 6 infeasible ones, 40 episodes per seed, and the five core arms."""
    present = set(run.cells())
    missing = [c for c in expected_cells() if c not in present]
    extra = sorted(present - set(expected_cells()))
    if missing or extra:
        raise MissingCellsError(
            f"expected {len(expected_cells())} cells, found {len(present)}; "
            f"missing {missing[:5]}{'...' if len(missing) > 5 else ''} ({len(missing)} total), "
            f"unexpected {extra[:5]}"
        )
    # PROTOCOL 12.9 item 4: exactly the five core arms, plus bm25 only from a second pass file
    core, with_bm25 = set(config.CORE_ARMS), set(config.CORE_ARMS) | {config.ARM_BM25}
    if set(run.arms) not in (core, with_bm25):
        raise ArmSetError(
            f"expected the arms {sorted(core)} (plus {config.ARM_BM25} only from a second pass) for a full run, found {run.arms}"
        )
    for cell in sorted(present):
        counts = run.seed_episode_counts(cell)
        if counts != {s: config.EPISODES_PER_SEED_CELL for s in config.DATASET_SEEDS}:
            raise MissingCellsError(
                f"cell {cell}: expected {config.EPISODES_PER_SEED_CELL} episodes for each of seeds "
                f"{list(config.DATASET_SEEDS)}, found {counts}"
            )
