"""Phase 6: TD(0) vs Monte-Carlo comparison (exp_id 16, context.md's
syllabus mapping). This is a validation/analysis experiment over TWO
already-tracked runs' outputs, not a new trained control policy -- so
unlike every other exp_id, it deliberately does NOT append a row to
results/run_log.csv, the same way items 2 (DP umbrella) and 20 (the
Phase 8 aggregate report) are already documented as excluded from that
log for the same reason (context.md's syllabus mapping notes). Forcing
an "avg_wait/throughput/cumulative_reward" row for an accuracy-of-value-
estimate analysis would misrepresent what it actually measures.

What this validates: agents/td_learning.py::TDLearningAgent learns
V^pi(s) for the heuristic baseline via bootstrapped TD(0) updates.
train_td_learning.py already validates that estimate against an
independent first-visit Monte-Carlo return estimate computed from the
SAME trajectories (collect_td_and_mc), over the full 3000-episode
training run, and already stores the resulting MAE/RMSE/s0 numbers in
results/td_learning/<config>/metrics.json -- that full run is the
authoritative source for those numbers and is NOT re-run here (it takes
~25-70 minutes per config; re-running it again just to make a plot would
be pure waste). What's missing from that run is the raw per-state (TD,
MC) pairs needed to actually SHOW the comparison -- those were discarded
after computing the aggregate MAE/RMSE. This script's only job is to
assemble the existing pieces into one clearly-labeled deliverable:
  - The authoritative MAE/RMSE/s0 numbers, read from
    results/td_learning/<config>/metrics.json (full 3000-episode run).
  - A per-state scatter plot, built from
    results/td_learning/<config>/td_vs_mc_samples.csv -- the smaller,
    faster 400-episode illustrative sample dashboard/
    precompute_td_vs_mc_samples.py already generates for the dashboard's
    "Exp 4" tab. Its own MAE over that smaller sample is reported
    alongside the authoritative one so the difference is visible rather
    than silently blended together.
Run `python dashboard/precompute_td_vs_mc_samples.py` first if the
sample CSVs don't exist yet.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONFIGS = ["domestic", "international"]
RESULTS_DIR = Path("results")
EXP_ID = 16


def load_authoritative_metrics(config_name: str) -> dict:
    path = RESULTS_DIR / "td_learning" / config_name / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- train TD(0) first (python train_td_learning.py), "
            f"exp_id 4, before running this comparison."
        )
    with open(path, "r") as f:
        metrics = json.load(f)
    required = ["mae_vs_mc", "rmse_vs_mc", "n_states_compared", "s0_td_value", "s0_mc_value", "mc_min_samples_threshold"]
    missing = [k for k in required if k not in metrics]
    if missing:
        raise KeyError(f"{path} is missing {missing} -- was it produced by an older version of train_td_learning.py?")
    return metrics


def load_sample_pairs(config_name: str) -> pd.DataFrame:
    path = RESULTS_DIR / "td_learning" / config_name / "td_vs_mc_samples.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `python dashboard/precompute_td_vs_mc_samples.py` first "
            f"to generate the per-state sample this report plots."
        )
    return pd.read_csv(path)


def make_comparison_figure(authoritative: dict, samples: dict) -> plt.Figure:
    n = len(samples)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, (config_name, df) in zip(axes, samples.items()):
        meta = authoritative[config_name]
        ax.scatter(df["mc_value"], df["td_value"], s=14, alpha=0.6, color="#0072B2")
        lo = min(df["mc_value"].min(), df["td_value"].min())
        hi = max(df["mc_value"].max(), df["td_value"].max())
        ax.plot([lo, hi], [lo, hi], color="#888888", linestyle="--", linewidth=1, label="TD = MC")
        sample_mae = float(np.mean(np.abs(df["td_value"] - df["mc_value"])))
        ax.set_title(
            f"{config_name.capitalize()}\n"
            f"full run (n={meta['n_states_compared']}): MAE={meta['mae_vs_mc']:.2f}, RMSE={meta['rmse_vs_mc']:.2f}\n"
            f"this plot's sample (n={len(df)}): MAE={sample_mae:.2f}",
            fontsize=10,
        )
        ax.set_xlabel("First-visit MC return estimate")
        ax.set_ylabel("TD(0) predicted value")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    authoritative = {name: load_authoritative_metrics(name) for name in CONFIGS}
    samples = {name: load_sample_pairs(name) for name in CONFIGS}

    print("=" * 80)
    print(f"Phase 6 -- TD(0) vs Monte-Carlo comparison (exp_id {EXP_ID})")
    print("No run_log.csv row: this is a validation analysis over the already-tracked")
    print("td_learning (exp_id 4) run's output, not a new control-policy run.")
    print("=" * 80)

    summary = {"exp_id": EXP_ID, "configs": {}}
    for name in CONFIGS:
        meta = authoritative[name]
        df = samples[name]
        sample_mae = float(np.mean(np.abs(df["td_value"] - df["mc_value"])))
        sample_rmse = float(np.sqrt(np.mean((df["td_value"] - df["mc_value"]) ** 2)))
        print(f"\n[{name}]")
        print(f"  Authoritative (full 3000-episode run, n={meta['n_states_compared']} states with "
              f">= {meta['mc_min_samples_threshold']} independent MC returns):")
        print(f"    MAE = {meta['mae_vs_mc']:.3f}   RMSE = {meta['rmse_vs_mc']:.3f}")
        print(f"    V(start-of-day state): TD = {meta['s0_td_value']:.2f}   MC = {meta['s0_mc_value']:.2f}")
        print(f"  Illustrative sample (n={len(df)} states, for the plot only):")
        print(f"    MAE = {sample_mae:.3f}   RMSE = {sample_rmse:.3f}")
        summary["configs"][name] = {
            "authoritative_n_states_compared": meta["n_states_compared"],
            "authoritative_mae_vs_mc": meta["mae_vs_mc"],
            "authoritative_rmse_vs_mc": meta["rmse_vs_mc"],
            "s0_td_value": meta["s0_td_value"],
            "s0_mc_value": meta["s0_mc_value"],
            "sample_n_states": len(df),
            "sample_mae_vs_mc": sample_mae,
            "sample_rmse_vs_mc": sample_rmse,
        }

    finding = (
        "TD(0)'s bootstrapped value estimate tracks the independent first-visit Monte-Carlo "
        "return estimate closely on domestic but diverges substantially more on international "
        f"(MAE {authoritative['domestic']['mae_vs_mc']:.2f} vs "
        f"{authoritative['international']['mae_vs_mc']:.2f}) -- consistent with this project's "
        "existing finding that international's much larger discretized state space leaves "
        "bootstrapped tabular methods (TD(0), SARSA, Q-Learning) with sparser per-state coverage "
        "than Monte Carlo's unbiased full-return estimate needs (see PROGRESS.md Section 5)."
    )
    summary["finding"] = finding
    print(f"\nFinding: {finding}")

    out_dir = RESULTS_DIR / "td0_vs_mc"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "comparison_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_dir / 'comparison_summary.json'}")

    fig = make_comparison_figure(authoritative, samples)
    plot_path = RESULTS_DIR / "plots" / "td0_vs_mc_comparison.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {plot_path}")
