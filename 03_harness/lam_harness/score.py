"""Run the arms over the datasets and write the run folder."""

import datetime
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

from . import HARNESS_VERSION, arms as arms_mod, config, metrics
from .data import check_not_partial, episodes_path, iter_sampled_episodes, read_manifest, verify_datasets
from .embed import file_sha256, read_embed_manifest
from .errors import (
    ArmSetError,
    EmbeddingCacheError,
    OutputExistsError,
    RunConfigError,
    SecondPassRefusedError,
    TextsListHashError,
    TextsMissingError,
)
from .texts import load_verified_tables, text_hash

PER_QUERY = "per_query.jsonl"
PER_QUERY_BM25 = "per_query_bm25.jsonl"
EPISODES = "episodes.jsonl"
RUN_CONFIG = "run_config.json"
DECISION = "decision.json"


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def dumps(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _write_lines(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(dumps(row))
            f.write("\n")


def environment():
    info = {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}
    return info


def episode_row(seed, ep, n_tokens):
    q = ep["query"]
    return {
        "seed": seed,
        "episode_id": ep["episode_id"],
        "horizon": ep["horizon"],
        "density": ep["density"],
        "filler_mix": ep["filler_mix"],
        "dependency_type": ep["dependency_type"],
        "n_items": len(ep["items"]),
        "item_tokens_sum": n_tokens,
        "n_required": len(q["required_item_ids"]),
        "overlap_required_mean": ep.get("overlap_required_mean"),
        "overlap_distractor_mean": ep.get("overlap_distractor_mean"),
        "overlap_filler_mean": ep.get("overlap_filler_mean"),
    }


def per_query_row(seed, ep, arm, order):
    items = ep["items"]
    n = len(items)
    if len(order) != n or sorted(order) != sorted(it["position"] for it in items):
        raise RunConfigError(f"episode {ep['episode_id']} arm {arm}: ranking is not a permutation of the {n} item positions")
    pos_by_id = {it["item_id"]: it["position"] for it in items}
    q = ep["query"]
    req = metrics.ranks_of(order, [pos_by_id[i] for i in q["required_item_ids"]])
    harm = metrics.ranks_of(order, [pos_by_id[i] for i in q["harmful_item_ids"]])
    dist = metrics.ranks_of(order, [pos_by_id[i] for i in q["distractor_item_ids"]])
    m = metrics.compute_metrics(n, req, harm)
    return {
        "seed": seed,
        "episode_id": ep["episode_id"],
        "arm": arm,
        "required_ranks": req,
        "harmful_ranks": harm,
        "distractor_ranks": dist,
        "last_required_rank": m["last_required_rank"],
        "recall": m["recall"],
        "sufficiency": m["sufficiency"],
        "harm": m["harm"],
        "stale_above_fresh": m["stale_above_fresh"],
    }


class Embeddings:
    """Vectors for one model, checked against the texts tables."""

    def __init__(self, name, emb_dir, texts_manifest, n_item_rows, n_query_rows):
        self.name = name
        self.manifest = read_embed_manifest(emb_dir)
        m = self.manifest
        if m["model"] != name:
            raise EmbeddingCacheError(f"--emb {name}={emb_dir}: expected model {name!r}, manifest says {m['model']!r}")
        if m.get("probe_only"):
            raise EmbeddingCacheError(f"{emb_dir}: a --limit-texts probe cannot be scored")
        for key in ("items_list_hash", "queries_list_hash"):
            if m[key] != texts_manifest[key]:
                raise EmbeddingCacheError(
                    f"{emb_dir}: expected {key} {texts_manifest[key]} (texts), embeddings were built from {m[key]}"
                )
        for fname, key in (("items.npy", "items_sha256"), ("queries.npy", "queries_sha256")):
            actual = file_sha256(Path(emb_dir) / fname)
            if actual != m[key]:
                raise EmbeddingCacheError(f"{emb_dir}/{fname}: expected sha256 {m[key]}, found {actual}")
        self.items = np.load(Path(emb_dir) / "items.npy", mmap_mode="r")
        self.queries = np.load(Path(emb_dir) / "queries.npy", mmap_mode="r")
        for label, arr, rows in (("items", self.items, n_item_rows), ("queries", self.queries, n_query_rows)):
            if arr.shape != (rows, m["dim"]) or arr.dtype != np.float32:
                raise EmbeddingCacheError(
                    f"{emb_dir}/{label}.npy: expected float32 shape {(rows, m['dim'])}, found {arr.dtype} {arr.shape}"
                )


def _check_arms(arms, emb_names, second_pass):
    allowed = {config.ARM_RANDOM, config.ARM_RECENCY, config.ARM_ORACLE}
    allowed |= {config.ARM_SIMILARITY_PREFIX + n for n in emb_names}
    if second_pass:
        if list(arms) != [config.ARM_BM25]:
            raise RunConfigError(f"expected --arms bm25 for the second pass, found {list(arms)}")
        return [config.ARM_BM25]
    bad = [a for a in arms if a not in allowed]
    if bad:
        raise RunConfigError(
            f"arms {bad} are not available: expected a subset of {sorted(allowed)} "
            f"(bm25 runs only as a second pass: score --second-pass RUN --arms bm25)"
        )
    return sorted(set(arms))


def _score_datasets(datasets, seeds, sample, arms, item_row, item_tokens, query_row, embs):
    """Yield (episode_row, [per_query rows]) in seed and file order."""
    for seed in seeds:
        master_seed, _ = read_manifest(datasets, seed)
        n = 0
        for ep in iter_sampled_episodes(episodes_path(datasets, seed), sample):
            items = ep["items"]
            rows_idx = None
            tokens_sum = 0
            if item_row is not None:
                rows_idx = []
                for it in items:
                    h = text_hash(it["text"])
                    r = item_row.get(h)
                    if r is None:
                        raise TextsMissingError(
                            f"episode {ep['episode_id']} item {it['item_id']}: expected its text in the texts table, found none"
                        )
                    rows_idx.append(r)
                    tokens_sum += item_tokens[r]
            q = ep["query"]
            qrow = None
            if query_row is not None:
                qrow = query_row.get(text_hash(q["text"]))
                if qrow is None:
                    raise TextsMissingError(
                        f"episode {ep['episode_id']}: expected the query text in the texts table, found none"
                    )
            pq = []
            for arm in arms:
                if arm == config.ARM_RECENCY:
                    order = arms_mod.recency(ep)
                elif arm == config.ARM_ORACLE:
                    order = arms_mod.oracle(ep)
                elif arm == config.ARM_RANDOM:
                    order = arms_mod.random_arm(ep, master_seed)
                elif arm == config.ARM_BM25:
                    order = arms_mod.bm25(ep)
                else:
                    emb = embs[arm[len(config.ARM_SIMILARITY_PREFIX):]]
                    order = arms_mod.similarity(ep, emb.items[np.array(rows_idx)], emb.queries[qrow])
                pq.append(per_query_row(master_seed, ep, arm, order))
            yield episode_row(master_seed, ep, tokens_sum), pq
            n += 1
        log(f"seed {seed}: {n} episodes scored")


def run_score(datasets, texts_dir, emb_dirs, runs_root, arms=None, sample=None, expected_hashes=None, now=None):
    """The score command. Returns the run folder path."""
    expected = config.EXPECTED_DATASET_SHA256 if expected_hashes is None else expected_hashes
    if not emb_dirs:
        raise RunConfigError("expected at least one --emb name=dir, found none")
    for name in emb_dirs:
        if name not in config.MODELS:
            raise RunConfigError(f"expected --emb names from {sorted(config.MODELS)}, found {name!r}")
    if "fake" in emb_dirs and sample is None:
        raise RunConfigError("expected --sample-per-cell together with --emb fake, found a full run")
    if sample is None and not {"qwen3", "bge"} <= set(emb_dirs):
        raise RunConfigError(f"expected both qwen3 and bge for a full run, found {sorted(emb_dirs)}")
    if sample is not None and sample < 1:
        raise RunConfigError(f"expected --sample-per-cell of at least 1, found {sample}")

    default_arms = [config.ARM_RANDOM, config.ARM_RECENCY, config.ARM_ORACLE]
    default_arms += [config.ARM_SIMILARITY_PREFIX + n for n in sorted(emb_dirs)]
    arm_list = _check_arms(default_arms if arms is None else arms, emb_dirs, second_pass=False)
    if sample is None and set(arm_list) != set(config.CORE_ARMS):
        # PROTOCOL 12.9 item 4: a full run holds exactly the five core arms, nothing more and nothing less
        raise ArmSetError(f"expected exactly the arms {sorted(config.CORE_ARMS)} for a full run, found {arm_list}")

    dataset_hashes = verify_datasets(datasets, expected)
    texts_manifest, item_rows, query_rows = load_verified_tables(texts_dir)
    embs = {
        name: Embeddings(name, d, texts_manifest, len(item_rows), len(query_rows))
        for name, d in sorted(emb_dirs.items())
    }

    run_config = {
        "harness_version": HARNESS_VERSION,
        "constants": config.section12_constants(),
        "dataset_hashes": {str(s): dataset_hashes[s] for s in sorted(dataset_hashes)},
        "texts_manifest": texts_manifest,
        "embeddings": {name: e.manifest for name, e in sorted(embs.items())},
        "arms": arm_list,
        "sample": sample,
        "environment": environment(),
    }
    config_bytes = (json.dumps(run_config, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    hash8 = hashlib.sha256(config_bytes).hexdigest()[:8]
    now = now or datetime.datetime.now(datetime.timezone.utc)
    name = config.RUN_NAME_PATTERN.format(stamp=now.strftime(config.RUN_STAMP_FORMAT), hash8=hash8)
    run_dir = Path(runs_root) / name
    work_dir = Path(runs_root) / (name + config.PARTIAL_SUFFIX)
    for existing in (run_dir, work_dir):
        if existing.exists():
            raise OutputExistsError(f"run folder {existing} already exists and will not be reused")
    # Fix round 2 M3: everything is written under <name>.partial and renamed to <name> as the last step,
    # so a failed score never leaves a folder that looks like a run.
    work_dir.mkdir(parents=True)
    with open(work_dir / RUN_CONFIG, "wb") as f:
        f.write(config_bytes)

    item_row = {r["sha256"]: r["row"] for r in item_rows}
    item_tokens = [r["tokens"] for r in item_rows]
    query_row = {r["sha256"]: r["row"] for r in query_rows}
    seeds = sorted(expected)
    ep_rows, pq_rows = [], []
    for erow, pq in _score_datasets(datasets, seeds, sample, arm_list, item_row, item_tokens, query_row, embs):
        ep_rows.append(erow)
        pq_rows.extend(pq)
    pq_rows.sort(key=lambda r: (r["seed"], r["episode_id"], r["arm"]))
    ep_rows.sort(key=lambda r: (r["seed"], r["episode_id"]))
    _write_lines(work_dir / EPISODES, ep_rows)
    _write_lines(work_dir / PER_QUERY, pq_rows)
    os.rename(work_dir, run_dir)
    log(f"run folder: {run_dir}")
    return run_dir


def run_second_pass(run_dir, datasets, arms, expected_hashes=None):
    """Write per_query_bm25.jsonl into an existing run folder. Never modifies existing files."""
    run_dir = Path(run_dir)
    check_not_partial(run_dir)
    arm_list = _check_arms(arms, [], second_pass=True)
    decision_path = run_dir / DECISION
    if not decision_path.is_file():
        raise SecondPassRefusedError(f"expected {decision_path} showing the bm25 trigger fired, found no such file")
    with open(decision_path, "r", encoding="utf-8") as f:
        decision = json.load(f)
    if not decision.get("bm25_trigger", {}).get("fired", False):
        raise SecondPassRefusedError(
            f"expected bm25_trigger.fired true in {decision_path}, found {decision.get('bm25_trigger')!r}"
        )
    out = run_dir / PER_QUERY_BM25
    if out.exists():
        raise OutputExistsError(f"{out} already exists and will not be overwritten")
    with open(run_dir / RUN_CONFIG, "r", encoding="utf-8") as f:
        run_config = json.load(f)
    expected = config.EXPECTED_DATASET_SHA256 if expected_hashes is None else expected_hashes
    found = verify_datasets(datasets, expected)
    recorded = run_config["dataset_hashes"]
    for seed, digest in found.items():
        if recorded.get(str(seed)) != digest:
            raise RunConfigError(f"seed {seed}: run folder recorded {recorded.get(str(seed))}, datasets now hash to {digest}")
    rows = []
    for _erow, pq in _score_datasets(datasets, sorted(expected), run_config["sample"], arm_list, None, None, None, None):
        rows.extend(pq)
    rows.sort(key=lambda r: (r["seed"], r["episode_id"], r["arm"]))
    _write_lines(out, rows)
    log(f"wrote {out}")
    return out
