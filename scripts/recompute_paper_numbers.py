"""Recompute the paper's main numbers from the stored rankings. Needs only numpy; takes seconds.

Shares no code with 03_harness or 05_analysis. Exits non-zero if a number differs from the paper.
"""
import collections
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
TYPES = ["long_range", "supersession", "aggregation", "indirection", "constraint"]
BGE, QWEN = "similarity_bge", "similarity_qwen3"


def read(name):
    with gzip.open(RES / name, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


meta = {(e["seed"], e["episode_id"]): e for e in read("episodes.jsonl.gz")}
rows = collections.defaultdict(lambda: collections.defaultdict(list))
for name in ("per_query.jsonl.gz", "per_query_bm25.jsonl.gz"):
    for q in read(name):
        e = meta[(q["seed"], q["episode_id"])]
        key = (q["arm"], e["horizon"], e["density"], e["filler_mix"], e["dependency_type"])
        rows[key][q["seed"]].append((q["required_ranks"], q["harmful_ranks"], e["item_tokens_sum"] / e["n_items"]))


def seed_means(key, fn):
    return np.array([np.mean([fn(x) for x in v]) for _, v in sorted(rows[key].items())])


def recall8(x):
    return sum(r <= 8 for r in x[0]) / len(x[0])


def recall(arm, typ, h=1024, d=8, mix="topical"):
    return seed_means((arm, h, d, mix, typ), recall8).mean()


def gap(arm, mix):
    return np.mean([recall("oracle", t, mix=mix) - recall(arm, t, mix=mix) for t in TYPES])


def kstar(arm, typ, h=1024):
    out = []
    for _, v in sorted(rows[(arm, h, 8, "topical", typ)].items()):
        last = sorted(max(x[0]) for x in v)
        out.append(last[math.ceil(0.9 * len(last)) - 1])
    return np.mean(out)


def tokens(arm):
    return np.mean([kstar(arm, t) * np.mean([x[2] for v in rows[(arm, 1024, 8, "topical", t)].values() for x in v])
                    for t in TYPES])


def widening(arm, d):
    out = []
    for t in TYPES:
        short = min(h for h in (16, 64) if (arm, h, d, "topical", t) in rows)
        for a, sign in ((arm, 1), ("oracle", -1)):
            out.append(sign * (recall(a, t, h=short, d=d) - recall(a, t, d=d)))
    return sum(out) / len(TYPES)


SUP = lambda arm: (arm, 1024, 8, "topical", "supersession")
stale = lambda arm: seed_means(SUP(arm), lambda x: float(any(r < x[0][0] for r in x[1]))).mean()
chance = seed_means(SUP(BGE), lambda x: len(x[1]) / (len(x[1]) + 1)).mean()

checks = [("episodes", len(meta), 22800, 0)]
checks += [("gap G, bge", gap(BGE, "topical"), 0.347, 3), ("gap G, Qwen3", gap(QWEN, "topical"), 0.384, 3),
           ("gap G, bge, diffuse", gap(BGE, "diffuse"), 0.316, 3), ("gap G, Qwen3, diffuse", gap(QWEN, "diffuse"), 0.355, 3)]
TABLE3 = {"long_range": (0.995, 0.970, 0.275, 0.005, 4.8), "supersession": (0.950, 0.900, 0.180, 0.010, 6.8),
          "aggregation": (0.573, 0.518, 0.445, 0.012, 46.4), "indirection": (0.487, 0.445, 0.500, 0.008, 705.0),
          "constraint": (0.260, 0.246, 0.160, 0.006, 664.8)}
for t, vals in TABLE3.items():
    for arm, v in zip((BGE, QWEN, "bm25", "random"), vals):
        checks.append((f"recall@8, {arm}, {t}", recall(arm, t), v, 3))
    checks.append((f"k*, bge, {t}", kstar(BGE, t), vals[4], 1))
for h, r, k in ((64, 0.70, 25), (256, 0.68, 72), (1024, 0.65, 286)):
    checks.append((f"bge recall@8, horizon {h}", np.mean([recall(BGE, t, h=h) for t in TYPES]), r, 2))
    checks.append((f"bge k*, horizon {h}", np.mean([kstar(BGE, t, h) for t in TYPES]), k, 0))
checks += [("Qwen3 k*, horizon 1024", np.mean([kstar(QWEN, t) for t in TYPES]), 310, 0),
           ("oracle k*", np.mean([kstar("oracle", t) for t in TYPES]), 2.4, 1),
           ("bge tokens", tokens(BGE), 3961, 0), ("oracle tokens", tokens("oracle"), 33, 0),
           ("stale above fresh, bge", stale(BGE), 0.83, 2), ("stale above fresh, Qwen3", stale(QWEN), 0.77, 2),
           ("stale above fresh, chance", chance, 0.58, 2),
           ("H1 widening, bge, density 2", widening(BGE, 2), 0.158, 3), ("H1 widening, bge, density 8", widening(BGE, 8), 0.045, 3),
           ("H1 widening, Qwen3, density 8", widening(QWEN, 8), 0.055, 3)]

bad = 0
for label, got, paper, nd in checks:
    ok = abs(got - paper) <= 0.5 * 10 ** -nd + 1e-9
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {label:42s} {got:10.4f}  paper {paper}")
print(f"\n{len(checks) - bad} of {len(checks)} match")
sys.exit(bool(bad))
