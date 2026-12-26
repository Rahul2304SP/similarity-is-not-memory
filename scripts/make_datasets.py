"""Generate the five frozen datasets (about 1.9 GB) and check them against the recorded hashes."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "01_stage_a_generator"
sys.path.insert(0, str(ROOT / "03_harness"))
from lam_harness import config, data

seeds = [int(s) for s in sys.argv[1:]] or list(config.DATASET_SEEDS)
for seed in seeds:
    out = data.dataset_dir(GEN / "datasets", seed)
    if not (out / config.EPISODES_FILENAME).exists():
        subprocess.run([sys.executable, "-m", "lam_stage_a.cli", "generate", "--preset", "full", "--seed", str(seed),
                        "--out", str(out)], cwd=GEN, check=True)
    ok = data.sha256_file(out / config.EPISODES_FILENAME) == config.EXPECTED_DATASET_SHA256[seed]
    print(f"seed {seed}: {'matches the recorded hash' if ok else 'HASH MISMATCH'}")
    if not ok:
        sys.exit(1)
