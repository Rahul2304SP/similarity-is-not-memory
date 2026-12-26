"""Dataset hash check, episode streaming, cell keys and sampling. Read only."""

import hashlib
import itertools
import json
from pathlib import Path

from . import config
from .errors import DatasetFormatError, DatasetHashError, PartialRunError


def open_dataset(path):
    """The only place a dataset file is opened. Always binary read mode."""
    return open(path, "rb")


def sha256_file(path, chunk=config.HASH_CHUNK_BYTES):
    h = hashlib.sha256()
    with open_dataset(path) as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def dataset_dir(root, seed):
    return Path(root) / config.DATASET_DIR_PATTERN.format(seed=seed)


def episodes_path(root, seed):
    return dataset_dir(root, seed) / config.EPISODES_FILENAME


def verify_datasets(root, expected=None):
    """Hash every episodes file and compare with the expected table.

    Returns {seed: sha256}. Raises DatasetHashError on any mismatch or missing file.
    """
    expected = config.EXPECTED_DATASET_SHA256 if expected is None else expected
    found = {}
    problems = []
    for seed in sorted(expected):
        path = episodes_path(root, seed)
        if not path.is_file():
            problems.append(f"seed {seed}: file not found at {path}")
            continue
        digest = sha256_file(path)
        found[seed] = digest
        if digest != expected[seed]:
            problems.append(f"seed {seed}: expected sha256 {expected[seed]}, found {digest}")
    if problems:
        raise DatasetHashError("dataset verification failed: " + "; ".join(problems))
    return found


def read_manifest(root, seed):
    """Read manifest.json next to a dataset. Returns (master_seed, infeasible_cell_tuples)."""
    path = dataset_dir(root, seed) / config.MANIFEST_FILENAME
    with open(path, "r", encoding="utf-8") as f:
        m = json.load(f)
    master = m.get("master_seed", m.get("config", {}).get("master_seed"))
    if master != seed:
        raise DatasetFormatError(f"{path}: expected master_seed {seed}, found {master!r}")
    cells = []
    for c in m.get("infeasible_cells", []):
        cells.append((c["horizon"], c["density"], c["filler_mix"], c["dependency_type"]))
    cells = tuple(sorted(cells))
    if cells != config.INFEASIBLE_CELLS:
        raise DatasetFormatError(
            f"{path}: expected infeasible cells {config.INFEASIBLE_CELLS}, found {cells}"
        )
    return master, cells


def iter_episodes(path):
    """Yield parsed episodes in file order."""
    with open_dataset(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line.decode("utf-8"))


def cell_key(ep):
    """(horizon, density, filler_mix, dependency_type)."""
    return (ep["horizon"], ep["density"], ep["filler_mix"], ep["dependency_type"])


def iter_sampled_episodes(path, per_cell):
    """Keep the first `per_cell` episodes of each cell, in file order."""
    if per_cell is None:
        yield from iter_episodes(path)
        return
    counts = {}
    for ep in iter_episodes(path):
        key = cell_key(ep)
        n = counts.get(key, 0)
        if n < per_cell:
            counts[key] = n + 1
            yield ep


def expected_cells():
    """Every cell of the grid except the infeasible ones, sorted."""
    infeasible = set(config.INFEASIBLE_CELLS)
    cells = [
        c
        for c in itertools.product(
            config.HORIZONS, config.DENSITIES, config.FILLER_MIXES, config.DEPENDENCY_TYPES
        )
        if c not in infeasible
    ]
    return sorted(cells)


def check_not_partial(run_dir):
    """PROTOCOL 12.9 / fix round 2 M3: every reader refuses a .partial run folder (a failed or unfinished score)."""
    name = Path(run_dir).name
    if name.endswith(config.PARTIAL_SUFFIX):
        raise PartialRunError(
            f"expected a finished run folder, found {run_dir} (a {config.PARTIAL_SUFFIX} folder is a failed or unfinished score)"
        )
