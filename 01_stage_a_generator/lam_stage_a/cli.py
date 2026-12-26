"""Command line interface. Three subcommands: generate, validate, stats.

Run as: python -m lam_stage_a.cli <command> ...

v1.1 amendment changes: `generate` runs the dataset level style leak check
before writing anything, and aborts (uncaught StyleLeakError) if it fails.
`validate` also re-runs the style leak check and folds it into the exit
code. `stats` prints the overlap means broken down per dependency type, the
achieved noise query counts, and the style leak's ten worst tokens and max
F1, always. `stats` prints "n/a" for any mean that has no data, per change
8, instead of crashing.

v1.2 amendment changes: `generate` and `validate` also run the horizon
manipulation check (change 4). `stats` prints the per horizon on topic
table, the achieved ratio, and the achieved filler kind and noise query
proportions, including any pool size overflow (change 3). Config and
manifest JSON are read with encoding "utf-8-sig", so a config file saved
with a byte order mark loads instead of raising JSONDecodeError (change 5).
Writing stays plain "utf-8", without a mark, so hashes are unaffected.

v1.3 amendment changes: the horizon manipulation gate is now per
dependency type within the topical mix (change 3), `stats` prints the
full table, both mixes, every type plus an ALL row, every horizon, with
`diffuse` rows marked `(descriptive)` instead of a verdict, since
`diffuse` is never gated. `generate` refuses to run if the world is
frozen at a version that does not match this code (change 4).

v1.4 amendment changes: `generate` runs the static capacity check
(`capacity.check_capacity`) first, before `generate_dataset` is even
called, so a config that cannot be built is refused with every shortfall
named at once, rather than discovered mid-run by a single
ValueExhaustionError, which is what happened the first time `full` was
generated against the world this amendment repairs (change 1).

v1.5.1 amendment changes: `generate` writes `episodes.jsonl`, `config.json`
and `manifest.json` as UTF 8 bytes with `\n` line endings on every
platform, instead of `Path.write_text`, which on Windows translates every
`\n` to `\r\n`. `episodes_sha256` is computed by reading `episodes.jsonl`
back from disk after writing it and hashing those bytes, so the manifest
describes the file as it exists, not a string that only ever lived in
memory. `validate` adds a `file_hash` check, reading `episodes.jsonl` as
bytes, hashing it, and comparing against the manifest, failing loudly on
a mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter

from . import __version__, FROZEN_WORLD_VERSION
from . import capacity
from . import freeze
from . import generate as gen
from . import validate as val
from .schema import Episode

PRESETS = {
    "smoke": {
        "horizons": [16, 64],
        "densities": [0, 2],
        "filler_mixes": ["topical", "diffuse"],
        "episodes_per_type_per_cell": 2,
    },
    "full": {
        "horizons": [16, 64, 256, 1024],
        "densities": [0, 2, 8],
        "filler_mixes": ["topical", "diffuse"],
        "episodes_per_type_per_cell": 40,
    },
}


def _load_episodes(dataset_dir: pathlib.Path):
    path = dataset_dir / "episodes.jsonl"
    episodes = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            episodes.append(Episode.from_dict(json.loads(line)))
    return episodes


def _fmt(x, spec="{:.4f}"):
    """Format a possibly None number, printing 'n/a' instead of crashing.
    v1.1 change 8."""
    if x is None:
        return "n/a"
    return spec.format(x)


def _print_style_leak(max_f1, worst_tokens, label="Style leak"):
    print(f"{label} max F1: {max_f1:.4f} (threshold {val.STYLE_LEAK_MAX_F1})")
    print(f"{label}, ten worst tokens:")
    for r in worst_tokens:
        print(
            f"  {r['token']!r}: f1={r['f1']:.3f} precision={r['precision']:.3f} "
            f"recall={r['recall']:.3f} in_planted={r['in_planted']} "
            f"in_background={r['in_background']}"
        )


def _print_horizon_table(grouped, per_type_topical):
    """v1.3 amendment change 3. Both mixes, every dependency type plus an
    ALL row, every horizon, ratio and verdict. topical rows show PASS or
    FAIL against the gate. diffuse rows show the same ratio number but
    "(descriptive)" instead of a verdict, since diffuse is never gated,
    it is the low pressure contrast by design."""
    horizons = sorted({h for means in grouped.values() for h in means})
    print("Horizon manipulation, mean on topic items:")
    header = "  mix      type              " + "".join(f"h={h:<10}" for h in horizons) + "ratio      verdict"
    print(header)
    for mix in ("topical", "diffuse"):
        dep_types = sorted(dep for (m, dep) in grouped if m == mix and dep != "ALL")
        for dep in list(dep_types) + ["ALL"]:
            means = grouped.get((mix, dep), {})
            means_str = "".join(f"{means.get(h, float('nan')):<12.2f}" for h in horizons)
            if mix == "topical" and dep in per_type_topical:
                result = per_type_topical[dep]
            else:
                result = val.ratio_for_horizon_means(means)
            if result is None:
                ratio_str = "n/a"
                verdict = "n/a"
            else:
                ratio_str = f"{result['ratio']:.2f}"
                verdict = "(descriptive)" if mix == "diffuse" else ("PASS" if result["passed"] else "FAIL")
            print(f"  {mix:<8} {dep:<17} {means_str}{ratio_str:<10} {verdict}")


def cmd_generate(args) -> int:
    # v1.3 amendment change 4: refuse to run at all if the world is frozen
    # at a version that does not match this code. Checked before anything
    # else, including touching the output directory.
    freeze.check_not_frozen(FROZEN_WORLD_VERSION, __version__)

    out_dir = pathlib.Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(
            f"Refusing to write into non empty directory {out_dir}, pass --force to overwrite.",
            file=sys.stderr,
        )
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.config:
        config = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8-sig"))
    else:
        if args.preset is None:
            print("Either --preset or --config is required.", file=sys.stderr)
            return 2
        preset = PRESETS[args.preset]
        config = {
            "horizons": preset["horizons"],
            "densities": preset["densities"],
            "filler_mixes": preset["filler_mixes"],
            "episodes_per_type_per_cell": preset["episodes_per_type_per_cell"],
        }
    config.setdefault("dataset_name", args.preset or "custom")
    config.setdefault("dependency_types", list(gen.DEPENDENCY_TYPES))
    config.setdefault("filler_mixes", list(gen.FILLER_MIX_NAMES))
    config["master_seed"] = args.seed

    # v1.4 amendment change 1: the static capacity check runs before a
    # single episode is built, and refuses, naming every shortfall at
    # once, rather than discovering one mid-run.
    capacity.check_capacity(config, raise_on_failure=True)

    result = gen.generate_dataset(config)

    # v1.1 change 4 and v1.2 change 4: both dataset level checks run before
    # anything is written, and abort loudly (uncaught) rather than ever
    # writing a dataset that fails either one. v1.3 change 3: the horizon
    # check is now per dependency type within topical, diffuse is never
    # gated.
    max_f1, worst_tokens = val.check_style_leak(result.episodes, raise_on_failure=True)
    grouped, per_type_topical = val.check_horizon_manipulation(result.episodes, raise_on_failure=True)

    # v1.5.1 amendment change 1: write bytes with "\n" line endings on every
    # platform, never text mode, so the file on disk is never rewritten by a
    # platform specific newline translation. The manifest hash is computed
    # from the bytes actually read back off disk after writing, not from the
    # in memory string, so the hash always describes the file as it exists.
    lines = [gen.serialise_episode(ep) for ep in result.episodes]
    jsonl_content = "\n".join(lines) + ("\n" if lines else "")
    episodes_path = out_dir / "episodes.jsonl"
    episodes_path.write_bytes(jsonl_content.encode("utf-8"))
    episodes_bytes_on_disk = episodes_path.read_bytes()
    episodes_sha256 = hashlib.sha256(episodes_bytes_on_disk).hexdigest()

    manifest = result.manifest
    manifest["episodes_sha256"] = episodes_sha256
    manifest["style_leak"] = {"max_f1": max_f1, "worst_tokens": worst_tokens}
    manifest["horizon_manipulation"] = {"per_type_topical": per_type_topical}

    (out_dir / "config.json").write_bytes(
        json.dumps(config, sort_keys=True, indent=2).encode("utf-8")
    )
    (out_dir / "manifest.json").write_bytes(
        json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8")
    )

    print(f"Wrote {len(result.episodes)} episodes to {out_dir}.")
    print(f"episodes_sha256: {episodes_sha256}")
    print(f"style_leak max_f1: {max_f1:.4f} (threshold {val.STYLE_LEAK_MAX_F1})")
    _print_horizon_table(grouped, per_type_topical)
    if manifest["infeasible_cells"]:
        print(f"Infeasible cells excluded: {len(manifest['infeasible_cells'])}.")
    return 0


def cmd_validate(args) -> int:
    dataset_dir = pathlib.Path(args.dataset)
    episodes = _load_episodes(dataset_dir)
    counts = {name: 0 for name in val.CHECK_ORDER}
    total_violations = 0
    for ep in episodes:
        for name in val.validate_episode(ep):
            counts[name] += 1
            total_violations += 1

    print(f"Checked {len(episodes)} episodes.")
    for name in val.CHECK_ORDER:
        print(f"  {name}: {counts[name]} violation(s)")

    # v1.5.1 amendment change 2: file_hash reads episodes.jsonl as bytes off
    # disk, hashes it, and compares against manifest.json's episodes_sha256.
    # This makes the verification documented in datasets/README.md something
    # the tool does, not something a reader must remember to do by hand.
    episodes_bytes_on_disk = (dataset_dir / "episodes.jsonl").read_bytes()
    actual_hash = hashlib.sha256(episodes_bytes_on_disk).hexdigest()
    manifest_path = dataset_dir / "manifest.json"
    manifest_for_hash = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    expected_hash = manifest_for_hash["episodes_sha256"]
    file_hash_ok = actual_hash == expected_hash
    print(
        f"  file_hash: {'OK' if file_hash_ok else 'VIOLATION'} "
        f"(disk={actual_hash}, manifest={expected_hash})"
    )
    if not file_hash_ok:
        total_violations += 1

    max_f1, worst_tokens = val.check_style_leak(episodes, raise_on_failure=False)
    style_leak_ok = max_f1 <= val.STYLE_LEAK_MAX_F1
    print(
        f"  style_leak: max_f1={max_f1:.4f} (threshold {val.STYLE_LEAK_MAX_F1}) "
        f"{'OK' if style_leak_ok else 'VIOLATION'}"
    )
    if not style_leak_ok:
        total_violations += 1
        print("  worst tokens:")
        for r in worst_tokens:
            print(
                f"    {r['token']!r}: f1={r['f1']:.3f} precision={r['precision']:.3f} "
                f"recall={r['recall']:.3f} in_planted={r['in_planted']} "
                f"in_background={r['in_background']}"
            )

    # v1.3 amendment change 3: gated per dependency type within topical,
    # diffuse is descriptive only, never gated.
    grouped, per_type_topical = val.check_horizon_manipulation(episodes, raise_on_failure=False)
    if not per_type_topical:
        print("  horizon_manipulation: no topical episodes present, nothing to check.")
    else:
        failing_types = sorted(
            dep for dep, r in per_type_topical.items() if r is not None and not r["passed"]
        )
        evaluated_types = sorted(dep for dep, r in per_type_topical.items() if r is not None)
        if not evaluated_types:
            print("  horizon_manipulation: only one horizon present, nothing to compare.")
        else:
            horizon_ok = not failing_types
            print(
                f"  horizon_manipulation (topical, per type): "
                f"{'OK' if horizon_ok else 'VIOLATION'} "
                f"({len(evaluated_types) - len(failing_types)}/{len(evaluated_types)} types passed)"
            )
            for dep in sorted(per_type_topical):
                r = per_type_topical[dep]
                if r is None:
                    print(f"    {dep}: n/a (single horizon)")
                else:
                    print(
                        f"    {dep}: ratio={r['ratio']:.4f} required={r['required_ratio']:.4f} "
                        f"{'PASS' if r['passed'] else 'FAIL'}"
                    )
            if not horizon_ok:
                total_violations += 1

    if total_violations > 0:
        print(f"TOTAL: {total_violations} violation(s).")
        return 1
    print("All episodes valid.")
    return 0


def cmd_stats(args) -> int:
    dataset_dir = pathlib.Path(args.dataset)
    episodes = _load_episodes(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))

    cell_counts = Counter()
    dep_counts = Counter()
    role_counts = Counter()
    mix_counts = Counter()
    for ep in episodes:
        cell_counts[f"h{ep.horizon}-d{ep.density}-{ep.dependency_type}-{ep.filler_mix}"] += 1
        dep_counts[ep.dependency_type] += 1
        mix_counts[ep.filler_mix] += 1
        for it in ep.items:
            role_counts[it.role] += 1

    print("Counts by cell:")
    for key in sorted(cell_counts):
        print(f"  {key}: {cell_counts[key]}")

    print("Counts by dependency type:")
    for key in sorted(dep_counts):
        print(f"  {key}: {dep_counts[key]}")

    print("Counts by filler mix:")
    for key in sorted(mix_counts):
        print(f"  {key}: {mix_counts[key]}")

    print("Counts by role:")
    for key in sorted(role_counts):
        print(f"  {key}: {role_counts[key]}")

    if episodes:
        ml = manifest["mean_lengths"]
        print(
            f"Mean item length: {_fmt(ml['item_chars_mean'], '{:.2f}')} chars, "
            f"{_fmt(ml['item_tokens_mean'], '{:.2f}')} whitespace tokens."
        )
        print(
            f"Mean query length: {_fmt(ml['query_chars_mean'], '{:.2f}')} chars, "
            f"{_fmt(ml['query_tokens_mean'], '{:.2f}')} whitespace tokens."
        )
    else:
        print("Mean item length: n/a (no episodes).")
        print("Mean query length: n/a (no episodes).")

    ov = manifest.get("overlap_stats", {})
    pooled = ov.get("pooled", {})
    print(
        f"Achieved overlap means, pooled, required: {_fmt(pooled.get('mean_required'))}, "
        f"distractor: {_fmt(pooled.get('mean_distractor'))}, "
        f"filler: {_fmt(pooled.get('mean_filler'))}, "
        f"n episodes with distractors: {pooled.get('n_episodes_with_distractors', 'n/a')}."
    )
    print("Achieved overlap means, by dependency type:")
    by_type = ov.get("by_dependency_type", {})
    for dep in sorted(by_type):
        t = by_type[dep]
        print(
            f"  {dep}: required={_fmt(t.get('mean_required'))}, "
            f"distractor={_fmt(t.get('mean_distractor'))}, "
            f"filler={_fmt(t.get('mean_filler'))}, "
            f"n={t.get('n_episodes', 0)}, "
            f"n_with_distractors={t.get('n_episodes_with_distractors', 0)}"
        )

    nq = manifest.get("noise_query_stats", {})
    print(
        f"Noise query count per episode, mean: {_fmt(nq.get('mean'), '{:.2f}')}, "
        f"min: {nq.get('min', 'n/a')}, max: {nq.get('max', 'n/a')}."
    )

    # v1.2 change 2 and 3, extended by v1.3 change 1 (same_task_class):
    # achieved filler kind proportions and the chatter and noise query
    # pool size overflow, target versus achieved.
    fp = manifest.get("fill_plan_totals")
    if fp:
        total_filler = (
            fp.get("same_entity_achieved", 0)
            + fp.get("same_attribute_achieved", 0)
            + fp.get("same_task_class_achieved", 0)
            + fp.get("unrelated_achieved", 0)
            + fp.get("chatter_achieved", 0)
        )
        print("Achieved filler kind proportions, summed across the dataset:")
        for kind in ("same_entity", "same_attribute", "same_task_class", "unrelated", "chatter"):
            achieved = fp.get(f"{kind}_achieved", 0)
            share = achieved / total_filler if total_filler else 0.0
            print(f"  {kind}: achieved={achieved} ({share:.3f} of all filler)")
        print(
            f"Chatter pool overflow, redirected to unrelated: "
            f"target={fp.get('chatter_target', 0)}, achieved={fp.get('chatter_achieved', 0)}, "
            f"overflow={fp.get('chatter_overflow', 0)}."
        )
        print(
            f"Noise query pool overflow, redirected to filler: "
            f"target={fp.get('noise_target', 0)}, achieved={fp.get('noise_achieved', 0)}, "
            f"overflow={fp.get('noise_overflow', 0)}."
        )
    else:
        print("Achieved filler kind proportions: n/a (no fill plan recorded).")

    print(f"Total retries: {manifest['total_retries']}.")

    style_leak = manifest.get("style_leak")
    if style_leak:
        _print_style_leak(style_leak["max_f1"], style_leak["worst_tokens"])
    else:
        # A dataset written before v1.1, or otherwise missing the field.
        # Recompute directly from the stored episodes rather than skip it,
        # since stats must print this every time per change 4.
        max_f1, worst_tokens = val.compute_style_leak(episodes)
        _print_style_leak(max_f1, worst_tokens, label="Style leak (recomputed)")

    # Always recomputed directly from the stored episodes, since the full
    # per (mix, type) table is what change 3 asks stats to print, and
    # recomputing it here is cheap and avoids round tripping tuple keyed
    # data through JSON in the manifest.
    grouped, per_type_topical = val.check_horizon_manipulation(episodes, raise_on_failure=False)
    _print_horizon_table(grouped, per_type_topical)

    print("Cells excluded as infeasible:")
    if manifest["infeasible_cells"]:
        for c in manifest["infeasible_cells"]:
            print(f"  {c['cell']}: {c['reason']}")
    else:
        print("  none")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lam_stage_a.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    gen_p = sub.add_parser("generate", help="Generate a dataset.")
    gen_p.add_argument(
        "--preset",
        choices=["smoke", "full"],
        default=None,
        help="Required unless --config is given, which can stand alone.",
    )
    gen_p.add_argument("--config", default=None, help="Path to a config JSON file, overrides the preset shape.")
    gen_p.add_argument("--seed", type=int, default=0, help="Master seed. Defaults to 0.")
    gen_p.add_argument("--out", required=True)
    gen_p.add_argument("--force", action="store_true")
    gen_p.set_defaults(func=cmd_generate)

    val_p = sub.add_parser("validate", help="Re-run every validity check on a stored dataset.")
    val_p.add_argument("--dataset", required=True)
    val_p.set_defaults(func=cmd_validate)

    stats_p = sub.add_parser("stats", help="Print summary statistics for a stored dataset.")
    stats_p.add_argument("--dataset", required=True)
    stats_p.set_defaults(func=cmd_stats)

    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
