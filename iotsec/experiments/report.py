# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Results tables (IQM + 95% bootstrap CIs) and the containment-vs-budget / collateral-vs-budget figures.

Colour: budget-dependent policies get the validated categorical palette in fixed order (DDQN = slot 1);
budget-independent references (upper bounds, no response, rules) are gray with distinct dash styles.
Every series also has its own marker, a legend, and the numbers are in summary.csv (table view).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .evaluate import METRICS
from .stats import summarise

BUDGETED = ["ddqn", "topk_tier0", "partition_local", "source_only", "fusion_rule", "risk_mlp"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # validated (light)
MARKERS = ["o", "s", "^", "D", "v", "P"]
REFERENCE = {"oracle": ":", "full_inspection": "--", "centralised_gnn": "-.", "no_response": "-",
             "block_all_boundary": (0, (1, 3)), "darktrace_rule": (0, (5, 2, 1, 2))}
GRAY = "#8a8a8a"


def _plot(summary: pd.DataFrame, metric: str, ylabel: str, title: str, path: Path, stat: str = "mean"):
    """stat = mean (zero-inflated counts: most single-seed outbreaks die out, so the IQM is often 0) or iqm."""
    lo_c, hi_c = (f"{metric}_mean_lo", f"{metric}_mean_hi") if stat == "mean" else (f"{metric}_lo", f"{metric}_hi")
    mid_c = f"{metric}_{stat}"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.0, 4.4), dpi=150)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b0b0b0")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for name, ls in REFERENCE.items():
        d = summary[summary.policy == name].sort_values("budget_frac")
        if len(d):
            ax.plot(d.budget_frac, d[mid_c], color=GRAY, linestyle=ls, linewidth=1.5, label=name)
    for i, name in enumerate(BUDGETED):
        d = summary[summary.policy == name].sort_values("budget_frac")
        if not len(d):
            continue
        c = PALETTE[i]
        ax.fill_between(d.budget_frac, d[lo_c], d[hi_c], color=c, alpha=0.12, linewidth=0)
        ax.plot(d.budget_frac, d[mid_c], color=c, linewidth=2, marker=MARKERS[i], markersize=6,
                markeredgecolor="white", markeredgewidth=1.0, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("budget fraction of full analysis cost (log scale)", color="#444444")
    ax.set_ylabel(ylabel, color="#444444")
    ax.set_title(title, loc="left", fontsize=11, color="#222222")
    ax.tick_params(colors="#555555")
    ax.legend(frameon=False, fontsize=7.5, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_report(df: pd.DataFrame, cfg: dict, out_dir: Path, verbose: bool = True) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "all_episodes.csv", index=False)
    metrics = [m for m in METRICS + ["decision_ms"] if m in df.columns]
    summ = summarise(df, metrics, ["policy", "budget_frac"], reps=int(cfg["eval"]["bootstrap"]))
    summ.to_csv(out_dir / "summary.csv", index=False)
    _plot(summ, "cross_infections", "cross-partition infections / episode (mean, 95% CI)",
          "Containment vs compute budget", out_dir / "containment_vs_budget.png")
    _plot(summ, "benign_restricted_pct", "benign traffic restricted, % (mean, 95% CI)",
          "Collateral vs compute budget", out_dir / "collateral_vs_budget.png")
    if verbose:
        b = cfg["env"]["budget_frac"]
        near = summ.loc[(summ.budget_frac - b).abs() == (summ.budget_frac - b).abs().min()]
        cols = ["policy", "budget_frac", "cross_infections_mean", "cross_infections_mean_lo", "cross_infections_mean_hi",
                "cross_infections_iqm", "final_infected_frac_mean", "benign_restricted_pct_mean", "bytes_per_step_mean"]
        print(near[cols].sort_values("cross_infections_mean").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(f"[report] -> {out_dir}")
    return summ
