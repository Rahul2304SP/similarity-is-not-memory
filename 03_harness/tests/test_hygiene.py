import ast
import importlib
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
PKG = HARNESS / "lam_harness"
EM = chr(0x2014)
EN = chr(0x2013)
FORBIDDEN_NET = {"socket", "urllib", "requests", "http"}
HEAVY = {"torch", "transformers", "tokenizers"}
LAZY_ALLOWED = {"embed.py", "texts.py"}


def _text_files():
    root = HARNESS.parent
    out = []
    for base in (HARNESS, root / "05_analysis"):
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in {".py", ".md", ".txt", ".json", ".csv"} and "__pycache__" not in p.parts:
                if ".pytest_cache" in p.parts or "_acceptance" in p.parts:
                    continue
                out.append(p)
    return out


def test_no_em_or_en_dash_anywhere():
    bad = []
    for p in _text_files():
        text = p.read_text(encoding="utf-8")
        if EM in text or EN in text:
            bad.append(str(p))
    assert bad == []


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name.split(".")[0], node
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0], node


def test_no_forbidden_network_imports_in_harness_or_analysis():
    for base in (PKG, HARNESS.parent / "05_analysis" / "lam_analysis"):
        for p in sorted(base.glob("*.py")):
            names = {n for n, _ in _imports(ast.parse(p.read_text(encoding="utf-8")))}
            assert names.isdisjoint(FORBIDDEN_NET), (p.name, names & FORBIDDEN_NET)


def _inside_function(tree, target):
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(fn):
                if node is target:
                    return True
    return False


def test_heavy_imports_only_inside_function_bodies_of_embed_and_texts():
    for p in sorted(PKG.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for name, node in _imports(tree):
            if name in HEAVY:
                assert p.name in LAZY_ALLOWED, f"{p.name} imports {name}"
                assert _inside_function(tree, node), f"{p.name} imports {name} at module level"


def test_analysis_never_imports_heavy_libraries():
    for p in sorted((HARNESS.parent / "05_analysis" / "lam_analysis").glob("*.py")):
        names = {n for n, _ in _imports(ast.parse(p.read_text(encoding="utf-8")))}
        assert names.isdisjoint(HEAVY), (p.name, names & HEAVY)


def test_offline_flags_set_before_transformers_import_and_local_files_only():
    for fname in LAZY_ALLOWED:
        src = (PKG / fname).read_text(encoding="utf-8")
        if "from transformers import" in src:
            assert src.index("HF_HUB_OFFLINE") < src.index("from transformers import")
            assert src.index("TRANSFORMERS_OFFLINE") < src.index("from transformers import")
    for fname in LAZY_ALLOWED:
        tree = ast.parse((PKG / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "from_pretrained":
                kws = {k.arg: k.value for k in node.keywords}
                assert "local_files_only" in kws and getattr(kws["local_files_only"], "value", None) is True


def test_every_module_imports_under_env_sys():
    sys.path.insert(0, str(HARNESS))
    try:
        for p in sorted(PKG.glob("*.py")):
            mod = "lam_harness" if p.stem == "__init__" else f"lam_harness.{p.stem}"
            importlib.import_module(mod)
    finally:
        sys.path.remove(str(HARNESS))
    assert "transformers" not in sys.modules
