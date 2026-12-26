"""Command line: aggregate."""

import argparse
import json
import sys
from pathlib import Path

from lam_harness import config
from lam_harness.data import check_not_partial
from lam_harness.errors import HarnessError, OutputExistsError, SampleRefusedError

from . import ANALYSIS_VERSION, bootstrap as bs, decision, figures, tables
from .load import check_complete, load_run


def aggregate(run_dir, allow_sample=False, out_dir=None, resamples=config.BOOTSTRAP_RESAMPLES):
    run_dir = Path(run_dir)
    check_not_partial(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir
    with open(run_dir / "run_config.json", "r", encoding="utf-8") as f:
        sample = json.load(f).get("sample")
    if sample is not None and not allow_sample:
        raise SampleRefusedError(f"expected a full run, found a sampled run (sample {sample}); pass --allow-sample to analyse it")
    for name in ("tables", "figures", "decision.json"):
        if (out_dir / name).exists():
            raise OutputExistsError(f"{out_dir / name} already exists and will not be overwritten")
    run = load_run(run_dir, verify=True)
    if run.sample is None:
        check_complete(run)  # a full run must be complete, whatever --allow-sample says
    rng = bs.make_rng()
    rng_bm25 = bs.make_rng(config.BOOTSTRAP_SEED_BM25)  # PROTOCOL 12.9 item 3: bm25 groups never use rng
    main_rows = tables.build_main(run, rng, resamples, rng_bm25)
    gap_rows = tables.build_gaps(run, rng, resamples, rng_bm25)
    endpoint_rows = tables.build_endpoint(run, rng, resamples, rng_bm25)
    cost_rows = tables.build_cost(run, rng, resamples, rng_bm25)
    cov_rows = tables.build_covariates(run)
    result = decision.decide(run, rng, resamples)
    result["analysis_version"] = ANALYSIS_VERSION
    result["sample"] = sample
    result["run_dir_name"] = run_dir.name
    result["bm25_included_in_tables"] = config.ARM_BM25 in run.arms
    out_dir.mkdir(parents=True, exist_ok=True)
    tables.write_all(out_dir, run, main_rows, gap_rows, endpoint_rows, cost_rows, cov_rows)
    figure_names = figures.make_figures(out_dir, main_rows, gap_rows, cost_rows)
    with open(out_dir / "decision.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    return {
        "out_dir": str(out_dir),
        "decision_model": result["decision_model"],
        "models_disagree": result["models_disagree"],
        "branch": result["branch"],
        "clears_noise_floor": result["clears_noise_floor"],
        "bm25_fired": result["bm25_trigger"]["fired"],
        "figures": figure_names,
    }


def build_parser():
    p = argparse.ArgumentParser(prog="lam_analysis.cli")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("--run-dir", required=True)
    a.add_argument("--allow-sample", action="store_true")
    a.add_argument("--out-dir", default=None, help="default: the run folder itself")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        summary = aggregate(args.run_dir, args.allow_sample, args.out_dir)
    except HarnessError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
