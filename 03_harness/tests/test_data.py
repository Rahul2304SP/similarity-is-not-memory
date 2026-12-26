import ast
import hashlib
from pathlib import Path

import pytest

import synth
from lam_harness import config, data
from lam_harness.errors import DatasetHashError

PKG = Path(__file__).resolve().parents[1] / "lam_harness"


def test_hash_mismatch_raises_with_expected_and_found(tmp_path):
    hashes = synth.write_dataset(tmp_path)
    assert data.verify_datasets(tmp_path, hashes) == hashes
    bad = {1001: "0" * 64}
    with pytest.raises(DatasetHashError) as exc:
        data.verify_datasets(tmp_path, bad)
    assert "0" * 64 in str(exc.value) and hashes[1001] in str(exc.value)


def test_missing_file_raises(tmp_path):
    with pytest.raises(DatasetHashError):
        data.verify_datasets(tmp_path, {1001: "0" * 64})


def test_sha256_in_chunks_matches_hashlib(tmp_path):
    p = tmp_path / "f.bin"
    payload = bytes(range(256)) * 9000
    p.write_bytes(payload)
    assert data.sha256_file(p, chunk=1000) == hashlib.sha256(payload).hexdigest()


def test_sampling_first_n_per_cell_in_file_order(tmp_path):
    synth.write_dataset(tmp_path, per_cell=4)
    path = data.episodes_path(tmp_path, 1001)
    full = list(data.iter_episodes(path))
    sampled = list(data.iter_sampled_episodes(path, 2))
    assert len(full) == 12 and len(sampled) == 6
    seen = {}
    expect = []
    for ep in full:
        k = data.cell_key(ep)
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= 2:
            expect.append(ep["episode_id"])
    assert [e["episode_id"] for e in sampled] == expect
    assert [e["episode_id"] for e in data.iter_sampled_episodes(path, None)] == [e["episode_id"] for e in full]


def test_cell_key_order():
    ep = synth.make_episode(1001, 16, 0, "topical", "long_range", 0)
    assert data.cell_key(ep) == (16, 0, "topical", "long_range")


def test_expected_cells_count():
    assert len(data.expected_cells()) == 4 * 3 * 2 * 5 - 6


def test_manifest_infeasible_cells_checked(tmp_path):
    synth.write_dataset(tmp_path)
    master, cells = data.read_manifest(tmp_path, 1001)
    assert master == 1001 and cells == config.INFEASIBLE_CELLS and len(cells) == 6


def _write_mode_calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name in ("write_text", "write_bytes", "unlink", "rename", "replace", "remove"):
                yield node, None
            if name == "open":
                mode = None
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    mode = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                        mode = kw.value.value
                yield node, mode


def test_no_module_opens_a_dataset_path_in_write_mode():
    """Static check: write mode opens and destructive calls never mention a dataset path."""
    offenders = []
    for path in sorted(PKG.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node, mode in _write_mode_calls(tree):
            segment = ast.get_source_segment(src, node) or ""
            writes = mode is None or any(c in str(mode) for c in "wax+")
            if writes and any(w in segment for w in ("datasets", "episodes_path", "dataset_dir", "dataset_file")):
                offenders.append((path.name, segment))
    assert offenders == []


def test_dataset_files_only_opened_through_open_dataset():
    src = (PKG / "data.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    opens = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "open":
                opens.append((fn.name, ast.get_source_segment(src, node)))
    for name, seg in opens:
        if name == "open_dataset":
            assert '"rb"' in seg
        else:
            assert name == "read_manifest" and '"r"' in seg
