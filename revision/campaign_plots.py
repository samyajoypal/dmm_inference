"""Scientific plots for the original simulation campaign, with visible failures.

Revised curves condition on valid tests. An effect with no valid tests is a
gap, never zero power. Archived aggregates are overlays only for matching
historical designs; no manuscript figure is modified.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .records import write_json


LEVELS = (.01, .05, .1)
METHODS = (("lrt", "LRT", "#0072B2", "o"),
           ("score", "Score", "#D55E00", "^"),
           ("wald", "Wald", "#009E73", "s"))
CELL_FIELDS = ("kind", "scenario", "n", "K", "p", "hypothesis", "component", "effect", "design")


def _comparison_index(comparison):
    result = {}
    for row in comparison.get("comparisons", []):
        key = tuple(row.get(name) for name in CELL_FIELDS) + (row["parameter"], row["metric"])
        if key in result:
            raise ValueError("Ambiguous archived comparison for plotting.")
        result[key] = row
    return result


def _archived_value(index, cell, parameter, metric):
    key = tuple(cell.get(name) for name in CELL_FIELDS) + (parameter, metric)
    row = index.get(key, {})
    if row.get("comparison_status") not in ("same_design", "same_design_unpaired_provenance", "diagnostic_only"):
        return np.nan
    value = row.get("archived")
    return float(value) if value is not None and np.isfinite(value) else np.nan


def curve_series(cells, method, level):
    """Return ordered x/rate/valid/attempted arrays, with zero-valid rates missing."""
    cells = sorted(cells, key=lambda cell: float(cell["effect"]))
    effects = [float(cell["effect"]) for cell in cells]
    if len(set(effects)) != len(effects):
        raise ValueError("Duplicate effect in a curve group.")
    rates, valid, attempted = [], [], []
    for cell in cells:
        test = cell["tests"][method]
        count = int(test["valid"])
        total = int(cell["attempted"])
        value = test["levels"][str(level)]["valid_only_rate"]
        if not 0 <= count <= total:
            raise ValueError("Invalid plotting denominator.")
        if count and (value is None or not np.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("Valid tests need a finite rejection probability.")
        rates.append(float(value) if count else np.nan)
        valid.append(count)
        attempted.append(total)
    return np.asarray(effects), np.asarray(rates), np.asarray(valid), np.asarray(attempted)


def _range(values):
    low, high = int(np.min(values)), int(np.max(values))
    return str(low) if low == high else f"{low}-{high}"


def _curve_figure(plt, cells, level, index):
    cells = sorted(cells, key=lambda cell: float(cell["effect"]))
    cell = cells[0]
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    fig.subplots_adjust(left=.10, right=.98, top=.87, bottom=.31)
    denominator_text, metadata = [], []
    effects = np.array([float(row["effect"]) for row in cells])
    diagnostic_effects = [float(row["effect"]) for row in cells if row.get("diagnostic_only")]
    if diagnostic_effects:
        for position, row in enumerate(cells):
            if not row.get("diagnostic_only"):
                continue
            left = (effects[position-1]+effects[position])/2 if position else effects[position]-.05
            right = (effects[position]+effects[position+1])/2 if position+1 < len(effects) else effects[position]+.05
            ax.axvspan(left, right, color="#F5E8D0", alpha=.65, zorder=0)
    for method, label, colour, marker in METHODS:
        x, y, valid, attempted = curve_series(cells, method, level)
        ax.plot(x, y, color=colour, marker=marker, linewidth=1.8, markersize=5,
                label=f"{label}: revised")
        old = np.array([_archived_value(index, row, method, f"rejection_rate_at_{level:g}") for row in cells])
        if np.any(np.isfinite(old)):
            ax.plot(x, old, color=colour, linestyle=":", linewidth=1.8, alpha=.85,
                    label=f"{label}: archived")
        denominator_text.append(f"{label}: {_range(valid)}/{_range(attempted)}")
        metadata.append({"method": method, "effect": x.tolist(),
                         "revised_valid_only_rate": [float(v) if np.isfinite(v) else None for v in y],
                         "valid": valid.tolist(), "attempted": attempted.tolist(),
                         "archived_rate": [float(v) if np.isfinite(v) else None for v in old]})
    ax.axhline(level, color="#666666", linestyle="--", linewidth=.9, label="Nominal")
    ax.set(xlabel=r"Effect size $\Delta$", ylabel="Rejection probability", ylim=(-.02, 1.02))
    ax.set_xticks(effects)
    ax.grid(axis="y", alpha=.22)
    ax.set_title(f"{cell['hypothesis']} | historical design | N={cell['n']} | nominal {level:.0%}", pad=13)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.54, .135), ncol=3,
               frameon=False, fontsize=8.5)
    fig.text(.10, .105, "Revised valid/attempted across effects: " + "; ".join(denominator_text), fontsize=8.5)
    fig.text(.10, .075, "Gaps indicate no valid tests. Archived curves are aggregate comparisons, not paired evidence.", fontsize=8)
    note = ("Shaded effects: near-empty generating component; diagnostic results only."
            if diagnostic_effects else "")
    if cell["hypothesis"] in ("T1", "T2"):
        note += ("\n" if note else "") + "Effect 0 is not the null for this historical power design."
    if note:
        fig.text(.10, .045, note, fontsize=8, va="top")
    return fig, {"kind": "power_curve", "hypothesis": cell["hypothesis"],
                 "design": "legacy", "n": cell["n"], "level": level,
                 "diagnostic_effects": diagnostic_effects, "series": metadata}


def _consistency_figure(plt, cells, index):
    cells = sorted(cells, key=lambda cell: int(cell["n"]))
    sizes = np.array([int(cell["n"]) for cell in cells])
    if len(set(sizes.tolist())) != len(sizes):
        raise ValueError("Duplicate sample size in consistency plot.")
    names = [rf"$\pi_{{{k}}}$" for k in range(1, 4)]
    names += [rf"$\alpha_{{{k}{m}}}$" for k in range(1, 4) for m in range(1, 4)]
    fig, axes = plt.subplots(4, 3, figsize=(12, 10.6))
    fig.subplots_adjust(left=.07, right=.98, top=.90, bottom=.08, hspace=.52, wspace=.27)
    metadata, legend = [], {}
    for ax, name in zip(axes.flat, names):
        values, counts, attempted = [], [], []
        for cell in cells:
            rows = [row for row in cell["parameters"] if row["parameter"] == name]
            if len(rows) > 1:
                raise ValueError("Duplicate parameter in consistency summary.")
            row = rows[0] if rows else {}
            count = int(row.get("estimate_valid", 0))
            value = row.get("rmse")
            values.append(float(value) if count and value is not None and np.isfinite(value) else np.nan)
            counts.append(count)
            attempted.append(int(cell["attempted"]))
        line, = ax.plot(sizes, values, color="#0072B2", marker="o", linewidth=1.7, markersize=4,
                        label="Revised: valid estimates")
        legend[line.get_label()] = line
        old = [_archived_value(index, cell, name, "rmse") for cell in cells]
        if np.any(np.isfinite(old)):
            line, = ax.plot(sizes, old, color="#777777", linestyle="--", linewidth=1.4,
                            label="Archived aggregate")
            legend[line.get_label()] = line
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes], fontsize=8)
        ax.set_title(name, fontsize=12)
        ax.set_ylabel("RMSE", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=.2)
        ax.text(.03, .96, f"Valid: {_range(counts)}/{_range(attempted)}", transform=ax.transAxes,
                fontsize=7.5, va="top", bbox={"facecolor": "white", "alpha": .75, "edgecolor": "none", "pad": 1})
        metadata.append({"parameter": name, "n": sizes.tolist(), "valid": counts,
                         "revised_rmse": [float(v) if np.isfinite(v) else None for v in values],
                         "archived_rmse": [float(v) if np.isfinite(v) else None for v in old]})
    for ax in axes[-1]:
        ax.set_xlabel("Sample size N", fontsize=9)
    fig.suptitle("Scenario 1: parameter RMSE as sample size increases", fontsize=14, y=.985)
    fig.legend(list(legend.values()), list(legend), loc="upper center", bbox_to_anchor=(.5, .96),
               ncol=2, frameon=False, fontsize=10)
    fig.text(.07, .025, "Point estimates use their own valid denominators. Missing results appear as gaps; archived differences are descriptive.", fontsize=9)
    return fig, {"kind": "consistency", "scenario": 1, "design": "legacy", "series": metadata}


def export_plots(summary, comparison, output, project_root):
    """Create new PNGs and a numerical plot manifest inside a fresh figures folder.

    ``comparison`` already contains archive values and source hashes from
    ``project_root``; figures never reopen or write an original data file.
    Only the original legacy power/consistency designs are plotted here.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    figure_directory = output / "figures"
    if figure_directory.exists() or (output / "plot_manifest.json").exists():
        raise FileExistsError("Plot outputs already exist; use a fresh report directory.")
    groups = {}
    for cell in summary.get("test_cells", []):
        if cell.get("kind") != "curve" or cell.get("design") != "legacy":
            continue
        if cell["hypothesis"] not in ("T1", "T2", "T3", "T4"):
            raise ValueError("Unknown curve hypothesis.")
        key = (cell["hypothesis"], cell["n"], cell["scenario"], cell["K"], cell["p"], cell["component"])
        groups.setdefault(key, []).append(cell)
    consistency = [cell for cell in summary.get("estimation_cells", [])
                   if cell.get("kind") == "consistency" and cell.get("scenario") == 1
                   and cell.get("K") == 3 and cell.get("p") == 3 and cell.get("design") == "legacy"]
    index = _comparison_index(comparison)
    output.mkdir(parents=True, exist_ok=True)
    figure_directory.mkdir(exist_ok=False)
    manifest = {"project_root": str(Path(project_root).resolve()),
                "archive_input_sha256": comparison.get("input_sha256", {}),
                "interpretation": "Revised rates condition on valid results; zero-valid points are gaps. Original-design plots only.",
                "figures": []}

    def save(figure, metadata, name):
        path = figure_directory / name
        try:
            with path.open("xb") as stream:
                figure.savefig(stream, format="png", dpi=250, facecolor="white")
        finally:
            plt.close(figure)
        manifest["figures"].append({**metadata, "path": str(path.relative_to(output)),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    for (hypothesis, n, scenario, K, p, component), cells in sorted(groups.items()):
        for level in LEVELS:
            fig, metadata = _curve_figure(plt, cells, level, index)
            save(fig, metadata, f"power_curve_{hypothesis}_legacy_N{n}_alpha_{level:g}.png")
    if consistency:
        fig, metadata = _consistency_figure(plt, consistency, index)
        save(fig, metadata, "consistency_S1_rmse.png")
    write_json(output / "plot_manifest.json", manifest)
    return manifest
