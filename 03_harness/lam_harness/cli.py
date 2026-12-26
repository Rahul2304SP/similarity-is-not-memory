"""Command line: verify, texts, embed, score."""

import argparse
import json
import sys

from . import config
from .errors import HarnessError


def _parse_emb(values):
    out = {}
    for v in values or []:
        if "=" not in v:
            raise HarnessError(f"expected --emb name=dir, found {v!r}")
        name, path = v.split("=", 1)
        out[name] = path
    return out


def build_parser():
    p = argparse.ArgumentParser(prog="lam_harness.cli")
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("verify", help="hash the five datasets and compare with STATUS.md")
    v.add_argument("--datasets", required=True)

    t = sub.add_parser("texts", help="write the distinct text tables (ENV_ML)")
    t.add_argument("--datasets", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--sample-per-cell", type=int, default=None)

    e = sub.add_parser("embed", help="embed the text tables (ENV_ML for real models)")
    e.add_argument("--model", required=True, choices=["qwen3", "bge", "fake"])
    e.add_argument("--texts", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    e.add_argument("--batch", type=int, default=None)
    e.add_argument("--limit-texts", type=int, default=None)

    s = sub.add_parser("score", help="run the arms and write a run folder (ENV_SYS)")
    s.add_argument("--datasets", required=True)
    s.add_argument("--texts")
    s.add_argument("--emb", action="append", default=[])
    s.add_argument("--runs-root")
    s.add_argument("--arms", nargs="+")
    s.add_argument("--sample-per-cell", type=int, default=None)
    s.add_argument("--second-pass", metavar="RUN_DIR")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            from .data import verify_datasets

            found = verify_datasets(args.datasets)
            for seed in sorted(found):
                print(f"seed {seed}: {found[seed]} OK")
            print(json.dumps({"verified": len(found), "status": "OK"}))
        elif args.command == "texts":
            from .texts import build_tables

            manifest = build_tables(args.datasets, args.out, args.sample_per_cell)
            print(json.dumps(manifest, sort_keys=True))
        elif args.command == "embed":
            from .embed import run_embed

            manifest = run_embed(
                args.model, args.texts, args.out, device=args.device, batch=args.batch, limit_texts=args.limit_texts
            )
            print(json.dumps(manifest, sort_keys=True))
        elif args.command == "score":
            from .score import run_score, run_second_pass

            if args.second_pass:
                out = run_second_pass(args.second_pass, args.datasets, args.arms or [])
                print(json.dumps({"second_pass": str(out)}))
            else:
                if not args.texts or not args.runs_root:
                    raise HarnessError("expected --texts and --runs-root for score, found one missing")
                run_dir = run_score(
                    args.datasets,
                    args.texts,
                    _parse_emb(args.emb),
                    args.runs_root,
                    arms=args.arms,
                    sample=args.sample_per_cell,
                )
                print(json.dumps({"run_dir": str(run_dir)}))
    except HarnessError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
