import datetime
import hashlib
import json

import pytest

import synth
from lam_harness import config, embed, score, texts
from lam_harness.errors import (
    ArmSetError,
    DatasetHashError,
    EmbeddingCacheError,
    OutputExistsError,
    PartialRunError,
    RunConfigError,
    SecondPassRefusedError,
)

T1 = datetime.datetime(2026, 11, 26, 12, 0, 0, tzinfo=datetime.timezone.utc)
T2 = datetime.datetime(2026, 11, 26, 12, 0, 1, tzinfo=datetime.timezone.utc)


@pytest.fixture()
def world(tmp_path):
    root = tmp_path / "datasets"
    hashes = synth.write_dataset(root)
    t = tmp_path / "texts"
    texts.build_tables(root, t, token_counter=synth.word_count_tokens, expected_hashes=hashes)
    e = tmp_path / "emb_fake"
    embed.run_embed("fake", t, e)
    return {"root": root, "hashes": hashes, "texts": t, "emb": e, "runs": tmp_path / "runs"}


def _run(w, now=T1, **kw):
    return score.run_score(
        w["root"], w["texts"], {"fake": w["emb"]}, w["runs"], sample=kw.pop("sample", 2),
        expected_hashes=w["hashes"], now=now, **kw
    )


def _rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def test_run_folder_contents_and_ordering(world):
    run = _run(world)
    cfg_bytes = (run / "run_config.json").read_bytes()
    assert run.name == f"stageA_20261126T120000Z_{hashlib.sha256(cfg_bytes).hexdigest()[:8]}"
    cfg = json.loads(cfg_bytes)
    assert cfg["sample"] == 2 and cfg["arms"] == ["oracle", "random", "recency", "similarity_fake"]
    assert cfg["dataset_hashes"] == {"1001": world["hashes"][1001]}
    assert cfg["constants"]["bootstrap"]["seed"] == 20261126
    eps = _rows(run / "episodes.jsonl")
    assert len(eps) == 6 and {"n_items", "item_tokens_sum", "n_required", "overlap_required_mean"} <= set(eps[0])
    pq = _rows(run / "per_query.jsonl")
    assert len(pq) == 6 * 4
    keys = [(r["seed"], r["episode_id"], r["arm"]) for r in pq]
    assert keys == sorted(keys)
    for r in pq:
        if r["arm"] == "oracle":
            assert r["required_ranks"] == [1] and r["recall"]["1"] == 1.0
        if "supersession" in r["episode_id"]:
            assert r["harm"] is not None and r["stale_above_fresh"] in (True, False)
        else:
            assert r["harm"] is None and r["stale_above_fresh"] is None
    h16 = [r for r in pq if "-h16-" in r["episode_id"]]
    assert all("32" not in r["recall"] for r in h16)


def test_two_runs_have_identical_per_query_bytes(world):
    a, b = _run(world, T1), _run(world, T2)
    assert (a / "per_query.jsonl").read_bytes() == (b / "per_query.jsonl").read_bytes()
    assert (a / "episodes.jsonl").read_bytes() == (b / "episodes.jsonl").read_bytes()


def test_run_refuses_dataset_hash_mismatch(world):
    with pytest.raises(DatasetHashError):
        score.run_score(world["root"], world["texts"], {"fake": world["emb"]}, world["runs"], sample=2,
                        expected_hashes={1001: "0" * 64}, now=T1)


def test_fake_requires_sample_and_full_run_requires_both_models(world):
    with pytest.raises(RunConfigError):
        score.run_score(world["root"], world["texts"], {"fake": world["emb"]}, world["runs"], sample=None,
                        expected_hashes=world["hashes"], now=T1)
    with pytest.raises(RunConfigError):
        score.run_score(world["root"], world["texts"], {"bge": world["emb"]}, world["runs"], sample=None,
                        expected_hashes=world["hashes"], now=T1)


def test_embedding_built_from_other_texts_is_refused(world, tmp_path):
    t2 = tmp_path / "texts2"
    root2 = tmp_path / "datasets2"
    h2 = synth.write_dataset(root2, per_cell=3)
    texts.build_tables(root2, t2, token_counter=synth.word_count_tokens, expected_hashes=h2)
    with pytest.raises(EmbeddingCacheError):
        score.run_score(world["root"], t2, {"fake": world["emb"]}, world["runs"], sample=2,
                        expected_hashes=world["hashes"], now=T1)


def test_probe_embeddings_are_refused(world, tmp_path):
    probe = tmp_path / "probe"
    embed.run_embed("fake", world["texts"], probe, limit_texts=4)
    with pytest.raises(EmbeddingCacheError):
        score.run_score(world["root"], world["texts"], {"fake": probe}, world["runs"], sample=2,
                        expected_hashes=world["hashes"], now=T1)


def test_bm25_cannot_run_in_first_pass(world):
    with pytest.raises(RunConfigError):
        _run(world, arms=["bm25"])


def test_second_pass_needs_decision_trigger_and_never_overwrites(world):
    run = _run(world)
    with pytest.raises(SecondPassRefusedError):
        score.run_second_pass(run, world["root"], ["bm25"], expected_hashes=world["hashes"])
    (run / "decision.json").write_text(json.dumps({"bm25_trigger": {"fired": False}}), encoding="utf-8")
    with pytest.raises(SecondPassRefusedError):
        score.run_second_pass(run, world["root"], ["bm25"], expected_hashes=world["hashes"])
    (run / "decision.json").write_text(json.dumps({"bm25_trigger": {"fired": True}}), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    out = score.run_second_pass(run, world["root"], ["bm25"], expected_hashes=world["hashes"])
    rows = _rows(out)
    assert len(rows) == 6 and {r["arm"] for r in rows} == {"bm25"}
    for name, content in before.items():
        assert (run / name).read_bytes() == content
    with pytest.raises(OutputExistsError):
        score.run_second_pass(run, world["root"], ["bm25"], expected_hashes=world["hashes"])


def test_cli_parser_exposes_the_four_subcommands():
    from lam_harness import cli

    p = cli.build_parser()
    ns = p.parse_args(["embed", "--model", "fake", "--texts", "t", "--out", "o", "--device", "cpu"])
    assert ns.command == "embed" and ns.device == "cpu"
    assert config.BATCH_CPU == 64 and config.BATCH_CUDA == 256


# ------------------------------------------------------------ fix round 2
def test_a_score_that_raises_midway_leaves_only_a_partial_folder_that_every_reader_refuses(world, monkeypatch):
    calls = {"n": 0}
    real = score.per_query_row

    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] >= 5:
            raise RuntimeError("simulated failure midway")
        return real(*a, **k)

    monkeypatch.setattr(score, "per_query_row", boom)
    with pytest.raises(RuntimeError):
        _run(world)
    names = sorted(p.name for p in world["runs"].iterdir())
    assert len(names) == 1 and names[0].endswith(config.PARTIAL_SUFFIX)
    partial = world["runs"] / names[0]
    assert (partial / "run_config.json").is_file() and not (partial / "per_query.jsonl").exists()
    # the second pass refuses it, before anything else
    with pytest.raises(PartialRunError):
        score.run_second_pass(partial, world["root"], ["bm25"], expected_hashes=world["hashes"])
    # the same run name is not reused over the leftover
    monkeypatch.setattr(score, "per_query_row", real)
    with pytest.raises(OutputExistsError):
        _run(world)


def test_a_finished_score_has_no_partial_folder_and_all_files_closed(world):
    run = _run(world)
    assert not run.name.endswith(config.PARTIAL_SUFFIX)
    assert sorted(p.name for p in world["runs"].iterdir()) == [run.name]
    assert sorted(p.name for p in run.iterdir()) == ["episodes.jsonl", "per_query.jsonl", "run_config.json"]


def test_a_full_run_needs_exactly_the_five_core_arms(world):
    both = {"qwen3": world["emb"], "bge": world["emb"]}
    five = ["random", "recency", "oracle", "similarity_qwen3", "similarity_bge"]
    for arms in (five[:-1], five[:3], [a for a in five if a != "recency"], five[:1] + five[3:]):
        with pytest.raises(ArmSetError):
            score.run_score(world["root"], world["texts"], both, world["runs"], arms=arms, sample=None,
                            expected_hashes=world["hashes"], now=T1)
    assert not world["runs"].exists() or list(world["runs"].iterdir()) == []
    # all five pass the arm check; the stand in embeddings are then refused for being the wrong model
    with pytest.raises(EmbeddingCacheError):
        score.run_score(world["root"], world["texts"], both, world["runs"], arms=five, sample=None,
                        expected_hashes=world["hashes"], now=T1)
    with pytest.raises(EmbeddingCacheError):
        score.run_score(world["root"], world["texts"], both, world["runs"], sample=None,
                        expected_hashes=world["hashes"], now=T1)
    # a sample may use any subset
    run = _run(world, arms=["random", "oracle"])
    assert json.loads((run / "run_config.json").read_text(encoding="utf-8"))["arms"] == ["oracle", "random"]
