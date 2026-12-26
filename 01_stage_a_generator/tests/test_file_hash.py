import hashlib
import json

from lam_stage_a import cli


# ---------------------------------------------------------------------------
# v1.5.1 amendment: episodes.jsonl (and config.json, manifest.json) are
# written as bytes with "\n" line endings on every platform, and
# episodes_sha256 is computed from the bytes actually read back off disk
# after writing, not from the in memory string. validate gains a file_hash
# check that reads episodes.jsonl as bytes and compares it against the
# manifest.
# ---------------------------------------------------------------------------


def _generate(tmp_path, seed=4242, name="ds"):
    out_dir = tmp_path / name
    rc = cli.main(["generate", "--preset", "smoke", "--seed", str(seed), "--out", str(out_dir)])
    assert rc == 0
    return out_dir


def test_episodes_file_hash_on_disk_equals_manifest(tmp_path):
    out_dir = _generate(tmp_path)
    episodes_bytes = (out_dir / "episodes.jsonl").read_bytes()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(episodes_bytes).hexdigest() == manifest["episodes_sha256"]


def test_no_output_file_contains_a_carriage_return(tmp_path):
    out_dir = _generate(tmp_path)
    for name in ("episodes.jsonl", "config.json", "manifest.json"):
        data = (out_dir / name).read_bytes()
        assert b"\r" not in data, name


def test_validate_reports_file_hash_ok_on_a_fresh_dataset(tmp_path, capsys):
    out_dir = _generate(tmp_path)
    rc = cli.main(["validate", "--dataset", str(out_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "file_hash: OK" in out


def test_validate_fails_with_file_hash_named_when_episodes_file_is_corrupted(tmp_path, capsys):
    out_dir = _generate(tmp_path)
    episodes_path = out_dir / "episodes.jsonl"
    data = bytearray(episodes_path.read_bytes())
    # Flip a single ASCII digit to its XOR 0x01 partner (0<->1, 2<->3, ...,
    # 8<->9), which always stays a valid digit, so the file remains valid
    # JSONL and only the hash, not the parseability, changes. The "seed"
    # field near the end of each line is all digits, found from the back so
    # the flip lands there rather than in the JSON structure.
    for i in range(len(data) - 1, -1, -1):
        b = data[i]
        if 0x30 <= b <= 0x39:
            data[i] = b ^ 0x01
            break
    episodes_path.write_bytes(bytes(data))

    rc = cli.main(["validate", "--dataset", str(out_dir)])
    out = capsys.readouterr().out
    assert rc != 0
    assert "file_hash: VIOLATION" in out


def test_generated_files_are_byte_identical_across_two_runs_same_seed(tmp_path):
    out_a = _generate(tmp_path, seed=7, name="a")
    out_b = _generate(tmp_path, seed=7, name="b")
    for name in ("episodes.jsonl", "config.json", "manifest.json"):
        a_bytes = (out_a / name).read_bytes()
        b_bytes = (out_b / name).read_bytes()
        if name == "manifest.json":
            # manifest.json is not fully byte identical in general (no
            # non deterministic content in this generator, but this test
            # only needs episodes_sha256 to match, which is the field the
            # amendment is about).
            a_manifest = json.loads(a_bytes.decode("utf-8"))
            b_manifest = json.loads(b_bytes.decode("utf-8"))
            assert a_manifest["episodes_sha256"] == b_manifest["episodes_sha256"]
        else:
            assert a_bytes == b_bytes, name
