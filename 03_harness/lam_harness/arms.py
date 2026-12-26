"""The six rankings. Each returns every item position, best first."""

import math
import random
import re

import numpy as np

from . import config


def _positions(ep):
    return sorted(it["position"] for it in ep["items"])


def required_positions(ep):
    by_id = {it["item_id"]: it["position"] for it in ep["items"]}
    return sorted(by_id[i] for i in ep["query"]["required_item_ids"])


def recency(ep):
    return sorted(_positions(ep), reverse=True)


def oracle(ep):
    req = set(required_positions(ep))
    ordered = recency(ep)
    return [p for p in ordered if p in req] + [p for p in ordered if p not in req]


def random_arm(ep, master_seed):
    rng = random.Random(config.RANDOM_SEED_FORMAT.format(master_seed=master_seed, episode_id=ep["episode_id"]))
    positions = _positions(ep)
    rng.shuffle(positions)
    return positions


def similarity(ep, item_vecs, query_vec):
    """item_vecs rows are aligned with ep['items']. Ties go to the later position."""
    positions = np.array([it["position"] for it in ep["items"]], dtype=np.int64)
    scores = np.asarray(item_vecs, dtype=np.float32) @ np.asarray(query_vec, dtype=np.float32)
    order = np.lexsort((-positions, -scores))
    return [int(positions[i]) for i in order]


def tokenize_bm25(text):
    return re.findall(config.BM25_TOKEN_PATTERN, text.lower())


def bm25_scores(ep):
    """BM25 score of every item, aligned with ep['items']."""
    k1, b = config.BM25_K1, config.BM25_B
    docs = [tokenize_bm25(it["text"]) for it in ep["items"]]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n
    df = {}
    tfs = []
    for d in docs:
        tf = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        tfs.append(tf)
        for t in tf:
            df[t] = df.get(t, 0) + 1
    query_tokens = sorted(set(tokenize_bm25(ep["query"]["text"])))
    idf = {t: math.log(1 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5)) for t in query_tokens}
    scores = []
    for d, tf in zip(docs, tfs):
        norm = 1 - b + b * (len(d) / avgdl) if avgdl > 0 else 1.0
        s = 0.0
        for t in query_tokens:
            f = tf.get(t, 0)
            if f:
                s += idf[t] * f * (k1 + 1) / (f + k1 * norm)
        scores.append(s)
    return scores


def bm25(ep):
    """Best first. Scores equal to 12 decimals tie (floating point ulp noise), ties go to the later position."""
    scores = bm25_scores(ep)
    pairs = sorted(zip((it["position"] for it in ep["items"]), scores), key=lambda ps: (-round(ps[1], 12), -ps[0]))
    return [p for p, _ in pairs]
