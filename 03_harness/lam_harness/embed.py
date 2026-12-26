"""Real and fake embedders and the sharded, resumable cache. Real models need ENV_ML."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import HARNESS_VERSION, config
from .errors import EmbeddingCacheError, OutputExistsError, RunConfigError, TextsListHashError
from .texts import (
    ITEMS_FILE,
    QUERIES_FILE,
    check_revision,
    expected_revision,
    list_hash,
    load_table,
    read_texts_manifest,
)

SHARD_DIR = "shards"
CACHE_KEY_FILE = "_cache_key.json"
MANIFEST_FILE = "embed_manifest.json"


class InterruptedForTest(Exception):
    """Raised only by the test hook that simulates a killed run."""


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(config.HASH_CHUNK_BYTES), b""):
            h.update(block)
    return h.hexdigest()


def query_text(model_name, query):
    return config.MODELS[model_name]["query_prompt"] + query


def l2_normalise(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (x / norms).astype(np.float32)


class FakeEmbedder:
    """16 dimensions from sha256 of the exact embedded string. No torch."""

    name = "fake"
    dim = 16
    dtype = "float32"
    device = "cpu"

    def encode(self, texts, batch=None):
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            digest = hashlib.sha256(t.encode("utf-8")).digest()
            vals = [int.from_bytes(digest[2 * j : 2 * j + 2], "big") / 65535.0 * 2.0 - 1.0 for j in range(self.dim)]
            out[i] = np.array(vals, dtype=np.float32)
        return l2_normalise(out)

    def versions(self):
        return {"torch": None, "transformers": None}


class HFEmbedder:
    """Qwen3-Embedding-0.6B or bge-base-en-v1.5, float32, local files only."""

    dtype = "float32"

    def __init__(self, model_name, device):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        spec = config.MODELS[model_name]
        check_revision(spec["path"], expected_revision(model_name))
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._transformers = transformers
        self.name = model_name
        self.dim = spec["dim"]
        self.device = device
        self.pooling = spec["pooling"]
        if device == "cpu":
            torch.set_num_threads(os.cpu_count())
        kwargs = {"padding_side": "left"} if self.pooling == "last_token_left_padding" else {}
        self.tokenizer = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True, **kwargs)
        self.model = AutoModel.from_pretrained(spec["path"], dtype=torch.float32, local_files_only=True)
        self.model.eval()
        self.model.to(device)

    def versions(self):
        return {"torch": self._torch.__version__, "transformers": self._transformers.__version__}

    def encode(self, texts, batch=config.BATCH_CPU):
        torch = self._torch
        parts = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self.tokenizer(
                    texts[i : i + batch],
                    padding=True,
                    truncation=True,
                    max_length=config.MAX_LENGTH,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                hidden = self.model(**enc).last_hidden_state
                if self.pooling == "cls":
                    pooled = hidden[:, 0]
                else:
                    mask = enc["attention_mask"]
                    if bool((mask[:, -1].sum() == mask.shape[0]).item()):
                        pooled = hidden[:, -1]
                    else:
                        last = mask.sum(dim=1) - 1
                        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
                parts.append(pooled.cpu().numpy())
        return np.concatenate(parts, axis=0).astype(np.float32)


def make_embedder(model_name, device):
    if model_name == "fake":
        return FakeEmbedder()
    return HFEmbedder(model_name, device)


def _atomic_save(path, array):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _check_cache_key(shard_dir, key):
    path = shard_dir / CACHE_KEY_FILE
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            stored = json.load(f)
        if stored != key:
            diffs = [f"{k}: expected {key[k]!r}, cache has {stored.get(k)!r}" for k in key if stored.get(k) != key[k]]
            raise EmbeddingCacheError(f"cache in {shard_dir} was built differently: " + "; ".join(diffs))
    else:
        shard_dir.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(key, f, indent=2, sort_keys=True)
            f.write("\n")


def _embed_table(kind, strings, embedder, shard_dir, shard_rows, batch, hook):
    """Embed `strings` in table order, shard by shard. Returns (array, computed_count, seconds)."""
    parts = []
    computed = 0
    seconds = 0.0
    n = len(strings)
    for si, start in enumerate(range(0, n, shard_rows)):
        stop = min(start + shard_rows, n)
        path = shard_dir / f"{kind}_{si:05d}.npy"
        shard = None
        if path.exists():
            try:
                shard = np.load(path)
            except (ValueError, OSError, EOFError) as exc:
                raise EmbeddingCacheError(
                    f"{path}: expected a readable float32 shard of shape {(stop - start, embedder.dim)}, "
                    f"found a truncated or corrupt file ({type(exc).__name__}: {exc})"
                ) from exc
            if shard.shape != (stop - start, embedder.dim) or shard.dtype != np.float32:
                shard = None
        if shard is None:
            chunk = strings[start:stop]
            order = sorted(range(len(chunk)), key=lambda i: (len(chunk[i]), i))
            t0 = time.perf_counter()
            vecs = embedder.encode([chunk[i] for i in order], batch)
            seconds += time.perf_counter() - t0
            shard = np.empty((len(chunk), embedder.dim), dtype=np.float32)
            shard[np.array(order, dtype=np.int64)] = vecs
            _atomic_save(path, shard)
            computed += len(chunk)
            log(f"{kind} shard {si} rows {start}..{stop} embedded")
            if hook is not None:
                hook(kind, si)
        else:
            log(f"{kind} shard {si} rows {start}..{stop} reused")
        parts.append(shard)
    if not parts:
        return np.empty((0, embedder.dim), dtype=np.float32), computed, seconds
    return np.concatenate(parts, axis=0), computed, seconds


def run_embed(
    model_name,
    texts_dir,
    out_dir,
    device="cpu",
    batch=None,
    limit_texts=None,
    shard_rows=config.SHARD_ROWS,
    embedder=None,
    stop_after_shards=None,
):
    """Embed both tables. Returns the manifest dict."""
    if model_name not in config.MODELS:
        raise RunConfigError(f"expected one of {sorted(config.MODELS)}, found model {model_name!r}")
    if device not in ("cpu", "cuda"):
        raise RunConfigError(f"expected device cpu or cuda, found {device!r}")
    if batch is None:
        batch = config.BATCH_CPU if device == "cpu" else config.BATCH_CUDA
    texts_dir, out_dir = Path(texts_dir), Path(out_dir)
    spec = config.MODELS[model_name]
    revision = "fake@none" if model_name == "fake" else check_revision(spec["path"], expected_revision(model_name))

    tmanifest = read_texts_manifest(texts_dir)
    item_rows = load_table(texts_dir / ITEMS_FILE)
    query_rows = load_table(texts_dir / QUERIES_FILE)
    for name, rows in (("items", item_rows), ("queries", query_rows)):
        actual = list_hash([r["sha256"] for r in rows])
        if actual != tmanifest[f"{name}_list_hash"]:
            raise TextsListHashError(
                f"{texts_dir} {name}: expected list hash {tmanifest[f'{name}_list_hash']}, table hashes to {actual}"
            )
    if limit_texts is not None:
        item_rows, query_rows = item_rows[:limit_texts], query_rows[:limit_texts]
    item_strings = [r["text"] for r in item_rows]
    query_strings = [query_text(model_name, r["text"]) for r in query_rows]

    if (out_dir / MANIFEST_FILE).exists():
        raise OutputExistsError(f"{out_dir / MANIFEST_FILE} already exists and will not be overwritten")
    shard_dir = out_dir / SHARD_DIR

    t_load = time.perf_counter()
    if embedder is None:
        embedder = make_embedder(model_name, device)
    load_seconds = time.perf_counter() - t_load
    versions = embedder.versions()
    # Fix round 2 M1: everything that changes a vector is in the key, so a resume under any other
    # setting is refused (the library versions come from the loaded embedder).
    key = {
        "model": model_name,
        "revision": revision,
        "device": device,
        "dtype": "float32",
        "batch": batch,
        "max_length": config.MAX_LENGTH,
        "shard_rows": shard_rows,
        "limit_texts": limit_texts,
        "items_list_hash": tmanifest["items_list_hash"],
        "queries_list_hash": tmanifest["queries_list_hash"],
        "query_prompt": spec["query_prompt"],
        "pooling": spec["pooling"],
        "harness_version": HARNESS_VERSION,
        "torch_version": versions["torch"],
        "transformers_version": versions["transformers"],
    }
    _check_cache_key(shard_dir, key)

    counter = {"n": 0}

    def hook(kind, si):
        counter["n"] += 1
        if stop_after_shards is not None and counter["n"] >= stop_after_shards:
            raise InterruptedForTest(f"stopped after {counter['n']} shards")

    items, items_computed, items_seconds = _embed_table("items", item_strings, embedder, shard_dir, shard_rows, batch, hook)
    queries, queries_computed, queries_seconds = _embed_table(
        "queries", query_strings, embedder, shard_dir, shard_rows, batch, hook
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "items.npy", items)
    np.save(out_dir / "queries.npy", queries)
    computed = items_computed + queries_computed
    seconds = items_seconds + queries_seconds
    manifest = {
        "harness_version": HARNESS_VERSION,
        "model": model_name,
        "repo": spec["repo"],
        "revision": revision,
        "device": device,
        "dtype": "float32",
        "torch_version": versions["torch"],
        "transformers_version": versions["transformers"],
        "batch": batch,
        "max_length": config.MAX_LENGTH,
        "dim": embedder.dim,
        "query_prompt": spec["query_prompt"],
        "items_list_hash": tmanifest["items_list_hash"],
        "queries_list_hash": tmanifest["queries_list_hash"],
        "items_rows": int(items.shape[0]),
        "queries_rows": int(queries.shape[0]),
        "limit_texts": limit_texts,
        "probe_only": limit_texts is not None,
        "shard_rows": shard_rows,
        "model_load_seconds": load_seconds,
        "texts_computed_this_run": computed,
        "seconds": seconds,
        "texts_per_second": (computed / seconds) if seconds > 0 else None,
        "items_texts_per_second": (items_computed / items_seconds) if items_seconds > 0 else None,
        "queries_texts_per_second": (queries_computed / queries_seconds) if queries_seconds > 0 else None,
        "items_sha256": file_sha256(out_dir / "items.npy"),
        "queries_sha256": file_sha256(out_dir / "queries.npy"),
    }
    with open(out_dir / MANIFEST_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def read_embed_manifest(emb_dir):
    with open(Path(emb_dir) / MANIFEST_FILE, "r", encoding="utf-8") as f:
        return json.load(f)
