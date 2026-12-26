import hashlib
import json

from lam_stage_a import cli
from lam_stage_a import generate as gen


def _config(seed, episodes_per_type_per_cell=2):
    return {
        "dataset_name": "smoke",
        "master_seed": seed,
        "horizons": [16, 64],
        "densities": [0, 2],
        "episodes_per_type_per_cell": episodes_per_type_per_cell,
    }


def _episodes_sha256(episodes):
    lines = [gen.serialise_episode(ep) for ep in episodes]
    content = "\n".join(lines) + ("\n" if lines else "")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_same_seed_gives_identical_hash():
    a = gen.generate_dataset(_config(1)).episodes
    b = gen.generate_dataset(_config(1)).episodes
    assert _episodes_sha256(a) == _episodes_sha256(b)


def test_different_seed_gives_different_hash():
    a = gen.generate_dataset(_config(1)).episodes
    b = gen.generate_dataset(_config(2)).episodes
    assert _episodes_sha256(a) != _episodes_sha256(b)


def test_more_episodes_leaves_earlier_ones_byte_identical():
    small = gen.generate_dataset(_config(1, episodes_per_type_per_cell=2)).episodes
    large = gen.generate_dataset(_config(1, episodes_per_type_per_cell=4)).episodes

    small_by_id = {ep.episode_id: gen.serialise_episode(ep) for ep in small}
    large_by_id = {ep.episode_id: gen.serialise_episode(ep) for ep in large}

    assert len(small_by_id) > 0
    for episode_id, serialised in small_by_id.items():
        assert large_by_id[episode_id] == serialised


# ---------------------------------------------------------------------------
# v1.5.1 amendment change 3: the manifest hash and the in memory string
# hashed the same content but Path.write_text on Windows rewrote every "\n"
# to "\r\n" on disk, so the two never actually described the same bytes.
# These tests go through the CLI and compare what is on disk, not only the
# manifest's recorded values, which is exactly the gap that let the fault
# through before.
# ---------------------------------------------------------------------------


def test_same_seed_gives_byte_identical_episodes_file_on_disk(tmp_path):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    rc = cli.main(["generate", "--preset", "smoke", "--seed", "1", "--out", str(out_a)])
    assert rc == 0
    rc = cli.main(["generate", "--preset", "smoke", "--seed", "1", "--out", str(out_b)])
    assert rc == 0

    bytes_a = (out_a / "episodes.jsonl").read_bytes()
    bytes_b = (out_b / "episodes.jsonl").read_bytes()
    assert bytes_a == bytes_b
    assert b"\r" not in bytes_a


def test_episodes_file_on_disk_hash_matches_manifest_not_just_in_memory_string(tmp_path):
    out_dir = tmp_path / "c"
    rc = cli.main(["generate", "--preset", "smoke", "--seed", "1", "--out", str(out_dir)])
    assert rc == 0

    disk_bytes = (out_dir / "episodes.jsonl").read_bytes()
    disk_hash = hashlib.sha256(disk_bytes).hexdigest()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert disk_hash == manifest["episodes_sha256"]
