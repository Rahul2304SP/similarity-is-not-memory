"""Tiny synthetic dataset in the frozen format, for tests only."""

import hashlib
import json
from pathlib import Path

from lam_harness import config


def make_episode(seed, horizon, density, mix, typ, index, n_items=None):
    n = n_items or horizon
    eid = f"syn-h{horizon}-d{density}-{typ}-{mix}-{index:05d}"
    items = []
    req_pos = (index * 3 + 1) % (n - 2)
    harm_pos = [req_pos - 1] if typ == "supersession" and req_pos >= 1 else []
    for p in range(n):
        role = "required" if p == req_pos else ("harmful" if p in harm_pos else "filler")
        items.append(
            {
                "item_id": f"i{p:04d}",
                "position": p,
                "role": role,
                "text": f"unit {seed} {typ} {index} slot {p} rollback plan value {(p * 7 + index) % 11}",
            }
        )
    query = {
        "text": f"what is the rollback plan for unit {seed} {typ} {index}?",
        "dependency_type": typ,
        "required_item_ids": [f"i{req_pos:04d}"],
        "harmful_item_ids": [f"i{p:04d}" for p in harm_pos],
        "distractor_item_ids": [f"i{(req_pos + 2) % n:04d}"] if typ == "long_range" else [],
    }
    return {
        "episode_id": eid,
        "horizon": horizon,
        "density": density,
        "filler_mix": mix,
        "dependency_type": typ,
        "items": items,
        "query": query,
        "overlap_required_mean": 0.5,
        "overlap_distractor_mean": None if not query["distractor_item_ids"] else 0.4,
        "overlap_filler_mean": 0.1,
    }


CELLS = [
    (16, 0, "topical", "long_range"),
    (16, 0, "topical", "supersession"),
    (32, 2, "diffuse", "long_range"),
]


def write_dataset(root, seed=1001, per_cell=4):
    """Write root/stageA_full_seed<seed>/ and return {seed: sha256}."""
    d = Path(root) / config.DATASET_DIR_PATTERN.format(seed=seed)
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for (h, den, mix, typ) in CELLS:
        for i in range(per_cell):
            lines.append(json.dumps(make_episode(seed, h, den, mix, typ, i), sort_keys=True))
    data = ("\n".join(lines) + "\n").encode("utf-8")
    (d / "episodes.jsonl").write_bytes(data)
    manifest = {
        "master_seed": seed,
        "infeasible_cells": [
            {"cell": f"h{h}-d{den}-{typ}-{mix}", "horizon": h, "density": den, "filler_mix": mix, "dependency_type": typ}
            for (h, den, mix, typ) in config.INFEASIBLE_CELLS
        ],
    }
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return {seed: hashlib.sha256(data).hexdigest()}


def word_count_tokens(texts):
    return [len(t.split()) for t in texts]
