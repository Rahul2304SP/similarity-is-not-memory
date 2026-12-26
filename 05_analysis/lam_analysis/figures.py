"""Four PNG figures, matplotlib Agg backend, topical mix. Every point carries its interval."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lam_harness import config  # noqa: E402

MIX = config.DECISION_MIX
DENSITIES = (2, 8)
TYPES = config.DEPENDENCY_TYPES
PNG_META = {"Software": None}
COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#ff7f0e", "#17becf", "#7f7f7f"]


def _series(rows, select):
    """{label: [(horizon, value, lo, hi)]} sorted by horizon. select(row) returns (label, horizon) or None."""
    out = {}
    for r in rows:
        s = select(r)
        if s is None:
            continue
        label, horizon = s
        out.setdefault(label, []).append((horizon, float(r["value"]), float(r["lo"]), float(r["hi"])))
    return {k: sorted(v) for k, v in sorted(out.items())}


def _plot_series(ax, series, colours):
    for i, (label, pts) in enumerate(series.items()):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lo = [max(0.0, p[1] - p[2]) for p in pts]
        hi = [max(0.0, p[3] - p[1]) for p in pts]
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=3, lw=1.2, capsize=2, label=label, color=colours[i % len(colours)])


def _grid(rows_by_panel, row_labels, col_labels, ylabel, title, path, logy=False, ylim=None):
    fig, axes = plt.subplots(
        len(row_labels), len(col_labels), figsize=(3.2 * len(col_labels), 2.9 * len(row_labels)), squeeze=False, sharex=True
    )
    for ri, rl in enumerate(row_labels):
        for ci, cl in enumerate(col_labels):
            ax = axes[ri][ci]
            series = rows_by_panel.get((rl, cl), {})
            _plot_series(ax, series, COLOURS)
            ax.set_xscale("log", base=2)
            ax.set_xticks(list(config.HORIZONS))
            ax.set_xticklabels([str(h) for h in config.HORIZONS])
            if logy:
                ax.set_yscale("log")
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_title(f"{cl}, {rl}", fontsize=8)
            ax.grid(alpha=0.3)
            if ri == len(row_labels) - 1:
                ax.set_xlabel("horizon (items in history)", fontsize=8)
            if ci == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            ax.tick_params(labelsize=7)
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6), fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=120, metadata=PNG_META)
    plt.close(fig)


def make_figures(out_dir, main_rows, gap_rows, cost_rows):
    out = Path(out_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    dens_labels = [f"density {d}" for d in DENSITIES]

    # 1. recall@8 against horizon, a panel per type, a line per arm, density 2 and 8.
    panels = {}
    for d in DENSITIES:
        for t in TYPES:
            panels[(f"density {d}", t)] = _series(
                main_rows,
                lambda r, d=d, t=t: (r["arm"], int(r["horizon"]))
                if r["metric"] == "recall" and int(r["k"]) == 8 and r["filler_mix"] == MIX
                and int(r["density"]) == d and r["dependency_type"] == t else None,
            )
    _grid(panels, dens_labels, list(TYPES), "recall@8 (fraction)",
          "recall@8 against horizon, topical filler, 95 percent bootstrap intervals", out / "fig1_recall8_by_horizon.png", ylim=(-0.02, 1.02))

    # 2. oracle_gap@8 against horizon per type for each embedding model.
    panels = {}
    for d in DENSITIES:
        for t in TYPES:
            panels[(f"density {d}", t)] = _series(
                gap_rows,
                lambda r, d=d, t=t: (r["model"], int(r["horizon"]))
                if int(r["k"]) == 8 and r["filler_mix"] == MIX and int(r["density"]) == d and r["dependency_type"] == t else None,
            )
    _grid(panels, dens_labels, list(TYPES), "oracle_gap@8 (fraction)",
          "oracle_gap@8 against horizon, topical filler, 95 percent bootstrap intervals", out / "fig2_oracle_gap8_by_horizon.png")

    # 3. harm@8 on supersession against horizon per arm, one panel per density.
    _harm_figure(out / "fig3_harm8_supersession.png", main_rows)

    # 4. k* against horizon per arm.
    panels = {(f"density {d}", t): _kstar_series(cost_rows, d, t) for d in DENSITIES for t in TYPES}
    _grid(panels, dens_labels, list(TYPES), "k* (items, log scale)",
          "k* against horizon, topical filler, 95 percent bootstrap intervals", out / "fig4_kstar_by_horizon.png", logy=True)
    return sorted(p.name for p in out.glob("*.png"))


def _kstar_series(cost_rows, d, t):
    out = {}
    for r in cost_rows:
        if r["filler_mix"] == MIX and int(r["density"]) == d and r["dependency_type"] == t:
            out.setdefault(r["arm"], []).append((int(r["horizon"]), float(r["kstar_value"]), float(r["kstar_lo"]), float(r["kstar_hi"])))
    return {k: sorted(v) for k, v in sorted(out.items())}


def _harm_figure(path, main_rows):
    """Figure 3: one panel per density."""
    fig, axes = plt.subplots(1, len(DENSITIES), figsize=(3.8 * len(DENSITIES), 3.2), squeeze=False, sharey=True)
    for ci, d in enumerate(DENSITIES):
        ax = axes[0][ci]
        series = _series(
            main_rows,
            lambda r, d=d: (r["arm"], int(r["horizon"]))
            if r["metric"] == "harm" and int(r["k"]) == 8 and r["filler_mix"] == MIX
            and int(r["density"]) == d and r["dependency_type"] == "supersession" else None,
        )
        _plot_series(ax, series, COLOURS)
        ax.set_xscale("log", base=2)
        ax.set_xticks(list(config.HORIZONS))
        ax.set_xticklabels([str(h) for h in config.HORIZONS])
        ax.set_title(f"supersession, density {d}", fontsize=9)
        ax.set_xlabel("horizon (items in history)", fontsize=8)
        ax.grid(alpha=0.3)
        if ci == 0:
            ax.set_ylabel("harm@8 (fraction of top 8)", fontsize=8)
        ax.tick_params(labelsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[0][-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6), fontsize=8)
    fig.suptitle("harm@8 on supersession against horizon, topical filler, 95 percent bootstrap intervals", fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    fig.savefig(path, dpi=120, metadata=PNG_META)
    plt.close(fig)
