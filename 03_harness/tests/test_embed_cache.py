import json
import shutil

import numpy as np
import pytest

import synth
from lam_harness import config, embed, texts
from lam_harness.errors import EmbeddingCacheError, ModelRevisionError, TextsListHashError


@pytest.fixture()
def tdir(tmp_path):
    root = tmp_path / "datasets"
    hashes = synth.write_dataset(root)
    out = tmp_path / "texts"
    texts.build_tables(root, out, sample_per_cell=None, token_counter=synth.word_count_tokens, expected_hashes=hashes)
    return out


def test_fake_embedder_deterministic_unit_norm_and_prompt_sensitive():
    f = embed.FakeEmbedder()
    a = f.encode(["alpha", "beta"])
    b = f.encode(["alpha", "beta"])
    assert a.dtype == np.float32 and a.shape == (2, 16)
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-6)
    assert not np.array_equal(a[0], a[1])
    q = embed.query_text("fake", "alpha")
    assert q != "alpha" and not np.array_equal(f.encode([q])[0], a[0])


def test_query_prompts_exact():
    assert embed.query_text("qwen3", "Q") == (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:Q"
    )
    assert embed.query_text("bge", "Q") == "Represent this sentence for searching relevant passages: Q"


def test_interrupted_sharded_run_resumes_to_identical_bytes(tdir, tmp_path):
    clean = tmp_path / "clean"
    m_clean = embed.run_embed("fake", tdir, clean, shard_rows=7)
    killed = tmp_path / "killed"
    with pytest.raises(embed.InterruptedForTest):
        embed.run_embed("fake", tdir, killed, shard_rows=7, stop_after_shards=2)
    assert len(list((killed / "shards").glob("items_*.npy"))) == 2
    assert not (killed / "items.npy").exists()
    m_resumed = embed.run_embed("fake", tdir, killed, shard_rows=7)
    for name in ("items.npy", "queries.npy"):
        assert (clean / name).read_bytes() == (killed / name).read_bytes()
    assert m_clean["items_sha256"] == m_resumed["items_sha256"]
    assert m_resumed["texts_computed_this_run"] < m_clean["texts_computed_this_run"]


def test_shard_size_does_not_change_the_vectors_for_fake(tdir, tmp_path):
    a = embed.run_embed("fake", tdir, tmp_path / "a", shard_rows=5)
    b = embed.run_embed("fake", tdir, tmp_path / "b", shard_rows=50000)
    assert a["items_sha256"] == b["items_sha256"] and a["queries_sha256"] == b["queries_sha256"]


def test_cache_for_a_different_text_list_is_refused(tdir, tmp_path):
    out = tmp_path / "emb"
    with pytest.raises(embed.InterruptedForTest):
        embed.run_embed("fake", tdir, out, shard_rows=7, stop_after_shards=1)
    # a second texts table with a different list
    root2 = tmp_path / "datasets2"
    hashes2 = synth.write_dataset(root2, per_cell=3)
    t2 = tmp_path / "texts2"
    texts.build_tables(root2, t2, token_counter=synth.word_count_tokens, expected_hashes=hashes2)
    with pytest.raises(EmbeddingCacheError) as exc:
        embed.run_embed("fake", t2, out, shard_rows=7)
    assert "items_list_hash" in str(exc.value)


def test_cache_for_a_different_batch_or_limit_is_refused(tdir, tmp_path):
    out = tmp_path / "emb"
    with pytest.raises(embed.InterruptedForTest):
        embed.run_embed("fake", tdir, out, shard_rows=7, stop_after_shards=1)
    with pytest.raises(EmbeddingCacheError):
        embed.run_embed("fake", tdir, out, shard_rows=7, batch=3)


def test_tampered_texts_table_is_refused(tdir, tmp_path):
    p = tdir / "items.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["text"] = row["text"] + " tampered"
    lines[0] = json.dumps(row, sort_keys=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(TextsListHashError):
        embed.run_embed("fake", tdir, tmp_path / "emb")


def test_limit_texts_probe_is_marked(tdir, tmp_path):
    m = embed.run_embed("fake", tdir, tmp_path / "probe", limit_texts=5)
    assert m["probe_only"] is True and m["items_rows"] == 5 and m["limit_texts"] == 5
    assert np.load(tmp_path / "probe" / "items.npy").shape == (5, 16)


def test_wrong_revision_file_is_refused(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    expected = texts.expected_revision("qwen3")
    with pytest.raises(ModelRevisionError):
        texts.check_revision(folder, expected)  # no REVISION.txt
    (folder / "REVISION.txt").write_text("Qwen/Qwen3-Embedding-0.6B@deadbeef\n", encoding="utf-8")
    with pytest.raises(ModelRevisionError) as exc:
        texts.check_revision(folder, expected)
    assert "deadbeef" in str(exc.value) and "97b0c614" in str(exc.value)
    (folder / "REVISION.txt").write_text(expected + "\n", encoding="utf-8")
    assert texts.check_revision(folder, expected) == expected


def test_real_model_revisions_pinned_to_the_protocol():
    assert texts.expected_revision("qwen3") == "Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert texts.expected_revision("bge") == "BAAI/bge-base-en-v1.5@a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"


def test_items_table_sorted_by_hash_with_tokens_and_manifest(tdir):
    rows = [json.loads(l) for l in (tdir / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    hashes = [r["sha256"] for r in rows]
    assert hashes == sorted(hashes) and [r["row"] for r in rows] == list(range(len(rows)))
    assert all(r["tokens"] == len(r["text"].split()) for r in rows)
    q = [json.loads(l) for l in (tdir / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("tokens" not in r for r in q)
    m = json.loads((tdir / "texts_manifest.json").read_text(encoding="utf-8"))
    assert m["items_list_hash"] == texts.list_hash(hashes)
    assert m["counts"] == {"items": len(rows), "queries": len(q)}
    shutil.rmtree(tdir)


# ------------------------------------------------------------ fix round 2
def _interrupted(tdir, out):
    with pytest.raises(embed.InterruptedForTest):
        embed.run_embed("fake", tdir, out, shard_rows=7, stop_after_shards=1)


def test_resume_after_a_query_prompt_change_is_refused(tdir, tmp_path, monkeypatch):
    out = tmp_path / "emb"
    _interrupted(tdir, out)
    monkeypatch.setitem(config.MODELS["fake"], "query_prompt", "a different prompt: ")
    with pytest.raises(EmbeddingCacheError) as exc:
        embed.run_embed("fake", tdir, out, shard_rows=7)
    assert "query_prompt" in str(exc.value)


def test_resume_after_a_pooling_change_is_refused(tdir, tmp_path, monkeypatch):
    out = tmp_path / "emb"
    _interrupted(tdir, out)
    monkeypatch.setitem(config.MODELS["fake"], "pooling", "mean")
    with pytest.raises(EmbeddingCacheError) as exc:
        embed.run_embed("fake", tdir, out, shard_rows=7)
    assert "pooling" in str(exc.value)


def test_resume_after_a_harness_version_change_is_refused(tdir, tmp_path, monkeypatch):
    out = tmp_path / "emb"
    _interrupted(tdir, out)
    monkeypatch.setattr(embed, "HARNESS_VERSION", "9.9.9")
    with pytest.raises(EmbeddingCacheError) as exc:
        embed.run_embed("fake", tdir, out, shard_rows=7)
    assert "harness_version" in str(exc.value)


def test_resume_after_a_library_version_change_is_refused(tdir, tmp_path):
    class Newer(embed.FakeEmbedder):
        def versions(self):
            return {"torch": "9.0.0", "transformers": "9.0.0"}

    out = tmp_path / "emb"
    _interrupted(tdir, out)
    with pytest.raises(EmbeddingCacheError) as exc:
        embed.run_embed("fake", tdir, out, shard_rows=7, embedder=Newer())
    assert "torch_version" in str(exc.value) and "transformers_version" in str(exc.value)


def test_resume_with_unchanged_settings_still_works_after_the_key_grew(tdir, tmp_path):
    out = tmp_path / "emb"
    _interrupted(tdir, out)
    key = json.loads((out / "shards" / "_cache_key.json").read_text(encoding="utf-8"))
    assert {"query_prompt", "pooling", "harness_version", "torch_version", "transformers_version"} <= set(key)
    assert embed.run_embed("fake", tdir, out, shard_rows=7)["probe_only"] is False


def test_truncated_or_corrupt_shard_raises_the_typed_cache_error(tdir, tmp_path):
    out = tmp_path / "emb"
    with pytest.raises(embed.InterruptedForTest):
        embed.run_embed("fake", tdir, out, shard_rows=7, stop_after_shards=2)
    shard = out / "shards" / "items_00000.npy"
    data = shard.read_bytes()
    shard.write_bytes(data[: len(data) // 2])  # cut inside the array data
    with pytest.raises(EmbeddingCacheError) as exc:
        embed.run_embed("fake", tdir, out, shard_rows=7)
    assert "items_00000.npy" in str(exc.value)
    shard.write_bytes(data[:20])  # cut inside the header
    with pytest.raises(EmbeddingCacheError):
        embed.run_embed("fake", tdir, out, shard_rows=7)
    shard.write_bytes(b"not a numpy file at all")
    with pytest.raises(EmbeddingCacheError):
        embed.run_embed("fake", tdir, out, shard_rows=7)
