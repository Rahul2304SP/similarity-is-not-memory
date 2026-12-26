"""Distinct text tables and token counts. The tokenizer needs ENV_ML; everything else does not."""

import hashlib
import json
import os
from pathlib import Path

from . import config
from .data import episodes_path, iter_sampled_episodes, read_manifest, verify_datasets
from .errors import (
    DatasetFormatError,
    ModelRevisionError,
    OutputExistsError,
    TextsListHashError,
)

ITEMS_FILE = "items.jsonl"
QUERIES_FILE = "queries.jsonl"
MANIFEST_FILE = "texts_manifest.json"


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def list_hash(hashes):
    """sha256 of the newline joined sorted hashes."""
    return hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()


def check_revision(model_dir, expected):
    """REVISION.txt in a model folder must equal '<repo>@<sha>'. Returns the string found."""
    path = Path(model_dir) / "REVISION.txt"
    if not path.is_file():
        raise ModelRevisionError(f"expected {path} holding {expected!r}, found no such file")
    found = path.read_text(encoding="utf-8").strip()
    if found != expected:
        raise ModelRevisionError(f"model folder {model_dir}: expected REVISION.txt {expected!r}, found {found!r}")
    return found


def expected_revision(model_name):
    spec = config.MODELS[model_name]
    return f"{spec['repo']}@{spec['revision']}"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            f.write("\n")


def load_table(path, verify=True):
    """Read a texts table. With verify, every row's hash and the order are checked."""
    rows = []
    with open(path, "r", encoding="utf-8", newline="\n") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if verify:
        previous = None
        for i, row in enumerate(rows):
            if row["row"] != i:
                raise TextsListHashError(f"{path}: expected row index {i}, found {row['row']}")
            actual = text_hash(row["text"])
            if actual != row["sha256"]:
                raise TextsListHashError(f"{path} row {i}: expected sha256 {row['sha256']}, text hashes to {actual}")
            if previous is not None and not previous < row["sha256"]:
                raise TextsListHashError(f"{path} row {i}: rows are not strictly sorted by sha256")
            previous = row["sha256"]
    return rows


def read_texts_manifest(texts_dir):
    with open(Path(texts_dir) / MANIFEST_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_verified_tables(texts_dir):
    """Load both tables and check their list hashes against the manifest.

    Returns (manifest, item_rows, query_rows).
    """
    texts_dir = Path(texts_dir)
    manifest = read_texts_manifest(texts_dir)
    item_rows = load_table(texts_dir / ITEMS_FILE)
    query_rows = load_table(texts_dir / QUERIES_FILE)
    for name, rows in (("items", item_rows), ("queries", query_rows)):
        actual = list_hash([r["sha256"] for r in rows])
        expected = manifest[f"{name}_list_hash"]
        if actual != expected:
            raise TextsListHashError(f"{texts_dir} {name}: expected list hash {expected}, table hashes to {actual}")
        if manifest["counts"][name] != len(rows):
            raise TextsListHashError(
                f"{texts_dir} {name}: expected {manifest['counts'][name]} rows, found {len(rows)}"
            )
    return manifest, item_rows, query_rows


def collect_distinct(datasets_root, sample_per_cell, seeds):
    """Distinct item and query texts across datasets, as {sha256: text}."""
    items, queries = {}, {}
    for seed in seeds:
        read_manifest(datasets_root, seed)
        for ep in iter_sampled_episodes(episodes_path(datasets_root, seed), sample_per_cell):
            for it in ep["items"]:
                t = it["text"]
                items.setdefault(text_hash(t), t)
            q = ep["query"]["text"]
            queries.setdefault(text_hash(q), q)
    return items, queries


def qwen_token_counter(batch_size=2048):
    """Token counter using Model A's tokenizer, add_special_tokens=False. Needs ENV_ML."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    spec = config.MODELS[config.TOKENIZER_MODEL]
    check_revision(spec["path"], expected_revision(config.TOKENIZER_MODEL))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)

    def count(texts):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], add_special_tokens=False)
            out.extend(len(ids) for ids in enc["input_ids"])
        return out

    return count


def build_tables(datasets_root, out_dir, sample_per_cell=None, token_counter=None, expected_hashes=None):
    """Write items.jsonl, queries.jsonl and texts_manifest.json. Returns the manifest."""
    out_dir = Path(out_dir)
    expected = config.EXPECTED_DATASET_SHA256 if expected_hashes is None else expected_hashes
    dataset_hashes = verify_datasets(datasets_root, expected)
    if (out_dir / MANIFEST_FILE).exists():
        raise OutputExistsError(f"{out_dir / MANIFEST_FILE} already exists and will not be overwritten")
    seeds = sorted(expected)
    items, queries = collect_distinct(datasets_root, sample_per_cell, seeds)
    item_hashes = sorted(items)
    query_hashes = sorted(queries)
    if token_counter is None:
        token_counter = qwen_token_counter()
    tokens = token_counter([items[h] for h in item_hashes])
    if len(tokens) != len(item_hashes):
        raise DatasetFormatError(f"token counter returned {len(tokens)} counts for {len(item_hashes)} texts")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        out_dir / ITEMS_FILE,
        ({"row": i, "sha256": h, "text": items[h], "tokens": tokens[i]} for i, h in enumerate(item_hashes)),
    )
    write_jsonl(
        out_dir / QUERIES_FILE,
        ({"row": i, "sha256": h, "text": queries[h]} for i, h in enumerate(query_hashes)),
    )
    manifest = {
        "counts": {"items": len(item_hashes), "queries": len(query_hashes)},
        "items_list_hash": list_hash(item_hashes),
        "queries_list_hash": list_hash(query_hashes),
        "dataset_hashes": {str(s): dataset_hashes[s] for s in sorted(dataset_hashes)},
        "sample_per_cell": sample_per_cell,
        "tokenizer": {
            "model": config.TOKENIZER_MODEL,
            "revision": expected_revision(config.TOKENIZER_MODEL),
            "add_special_tokens": False,
        },
    }
    with open(out_dir / MANIFEST_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest
