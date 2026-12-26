"""Download the two embedding models at the pinned revisions into models/ (or LAM_MODELS_DIR)."""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_harness"))
from lam_harness import config

for name in ("bge", "qwen3"):
    m = config.MODELS[name]
    snapshot_download(m["repo"], revision=m["revision"], local_dir=m["path"],
                      allow_patterns=["*.json", "*.txt", "*.safetensors", "1_Pooling/*"], ignore_patterns=["onnx/*"])
    (Path(m["path"]) / "REVISION.txt").write_text(f"{m['repo']}@{m['revision']}\n", encoding="utf-8")
    print(name, "ready in", m["path"])
