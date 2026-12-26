"""Every constant of PROTOCOL Section 12 and of SPEC_stage_a_eval.md, nowhere else."""

import os
from pathlib import Path

# Where scripts/fetch_models.py puts the embedding models. Override with LAM_MODELS_DIR.
MODELS_DIR = Path(os.environ.get("LAM_MODELS_DIR", Path(__file__).resolve().parents[2] / "models"))

# ---------------------------------------------------------------- datasets
DATASET_SEEDS = (1001, 1002, 1003, 1004, 1005)
DATASET_DIR_PATTERN = "stageA_full_seed{seed}"
EPISODES_FILENAME = "episodes.jsonl"
MANIFEST_FILENAME = "manifest.json"

# From STATUS.md. A run is refused on any mismatch.
EXPECTED_DATASET_SHA256 = {
    1001: "adad1f88e3bafc4013bd10545e2908884d41a09ae5aa7508c22ef92064732df2",
    1002: "ca6cb00f9d46c6060fcd4826defb482d51c28dd42d45e56e2367723d3b2b7e59",
    1003: "5274a37a7ac3389c8fb6c216fa0bc3ee4c09ee83b3066b6e0ed8e8483b805db2",
    1004: "4eed3311b7aa5d41db29f27ea0b765d2101a27b298475ffd4d1cb04d2086519b",
    1005: "8c366b06c72c748bba6431ec9be0283da6d3c1e539b206709f775b06c6468a48",
}
HASH_CHUNK_BYTES = 1 << 20

# The grid of the frozen world.
HORIZONS = (16, 64, 256, 1024)
DENSITIES = (0, 2, 8)
FILLER_MIXES = ("topical", "diffuse")
DEPENDENCY_TYPES = ("long_range", "supersession", "indirection", "aggregation", "constraint")
# (horizon, density, filler_mix, dependency_type): the 6 cells that cannot be built.
INFEASIBLE_CELLS = tuple(
    sorted(
        (16, 8, mix, typ)
        for mix in FILLER_MIXES
        for typ in ("indirection", "aggregation", "constraint")
    )
)
EPISODES_PER_SEED_CELL = 40

# ---------------------------------------------------------------- metrics (12.4)
KS = (1, 2, 4, 8, 16, 32)
SUFFICIENCY_TARGET = 0.9
KV_BYTES_PER_TOKEN = 2 * 36 * 8 * 128 * 2  # Qwen3-8B: 147,456

# ---------------------------------------------------------------- arms (12.3)
RANDOM_SEED_FORMAT = "{master_seed}|{episode_id}|random"
BM25_K1 = 1.5
BM25_B = 0.75
BM25_TOKEN_PATTERN = r"[a-z0-9]+"
ARM_RANDOM = "random"
ARM_RECENCY = "recency"
ARM_ORACLE = "oracle"
ARM_BM25 = "bm25"
ARM_SIMILARITY_PREFIX = "similarity_"
# PROTOCOL 12.9 item 4: a full run holds exactly these five arms (bm25 is added only by a second pass file).
CORE_ARMS = (
    ARM_ORACLE,
    ARM_RANDOM,
    ARM_RECENCY,
    ARM_SIMILARITY_PREFIX + "bge",
    ARM_SIMILARITY_PREFIX + "qwen3",
)

# ---------------------------------------------------------------- embedding (12.1, 12.2)
MAX_LENGTH = 512
SHARD_ROWS = 20000
BATCH_CPU = 64
BATCH_CUDA = 256
QWEN_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
FAKE_QUERY_PROMPT = "fake-query: "

MODELS = {
    "qwen3": {
        "repo": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "path": str(MODELS_DIR / "Qwen" / "Qwen3-Embedding-0.6B"),
        "dim": 1024,
        "pooling": "last_token_left_padding",
        "query_prompt": QWEN_QUERY_PROMPT,
    },
    "bge": {
        "repo": "BAAI/bge-base-en-v1.5",
        "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "path": str(MODELS_DIR / "BAAI" / "bge-base-en-v1.5"),
        "dim": 768,
        "pooling": "cls",
        "query_prompt": BGE_QUERY_PROMPT,
    },
    "fake": {
        "repo": "fake",
        "revision": "none",
        "path": None,
        "dim": 16,
        "pooling": "sha256",
        "query_prompt": FAKE_QUERY_PROMPT,
    },
}
TOKENIZER_MODEL = "qwen3"  # Section 12.4: token counts use Model A's tokenizer

# ---------------------------------------------------------------- aggregation (12.5, 12.6, 9)
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261126
BOOTSTRAP_SEED_BM25 = 20261127  # PROTOCOL 12.9 item 3: bm25 groups draw from their own generator
INTERVAL_PERCENTILES = (2.5, 97.5)
NOISE_FLOOR = 0.02
G_LOW = 0.05
G_HIGH = 0.20
G_REFERENCE = 0.10
DECISION_HORIZON = 1024
DECISION_DENSITY = 8
DECISION_MIX = "topical"
DIFFUSE_MIX = "diffuse"
DECISION_K = 8
H4_HORIZONS = (64, 256, 1024)
H4_DENSITY = 8
H1_DENSITIES = (2, 8)
LONG_HORIZON = 1024
HARM_TYPE = "supersession"

# ---------------------------------------------------------------- files
RUN_NAME_PATTERN = "stageA_{stamp}_{hash8}"
RUN_STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
PARTIAL_SUFFIX = ".partial"  # a run folder under construction or left by a failed score


def section12_constants():
    """The constants written into run_config.json, in a JSON friendly form."""
    return {
        "ks": list(KS),
        "sufficiency_target": SUFFICIENCY_TARGET,
        "kv_bytes_per_token": KV_BYTES_PER_TOKEN,
        "random_seed_format": RANDOM_SEED_FORMAT,
        "bm25": {"k1": BM25_K1, "b": BM25_B, "token_pattern": BM25_TOKEN_PATTERN},
        "max_length": MAX_LENGTH,
        "shard_rows": SHARD_ROWS,
        "models": {
            name: {k: v for k, v in spec.items() if k != "path"}
            for name, spec in sorted(MODELS.items())
        },
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "seed_bm25": BOOTSTRAP_SEED_BM25,
            "interval_percentiles": list(INTERVAL_PERCENTILES),
        },
        "noise_floor": NOISE_FLOOR,
        "decision": {
            "horizon": DECISION_HORIZON,
            "density": DECISION_DENSITY,
            "mix": DECISION_MIX,
            "k": DECISION_K,
            "g_low": G_LOW,
            "g_high": G_HIGH,
            "g_reference": G_REFERENCE,
        },
        "infeasible_cells": [list(c) for c in INFEASIBLE_CELLS],
    }
