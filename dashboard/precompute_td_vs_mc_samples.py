"""Precomputes a per-state TD(0) vs first-visit Monte Carlo comparison
sample for the dashboard's "Exp 4: Grid World - TD" panel.

TD(0) prediction (agents/td_learning.py) evaluates a FIXED policy (the
heuristic baseline) rather than choosing actions, so it can't run through
the same playback view as the control agents. train_td_learning.py
already validates its learned V(s) against a first-visit MC return
estimate computed from the same trajectories (collect_td_and_mc) -- this
script reuses that exact function, just with a smaller episode budget,
to produce a small per-state (TD value, MC value) sample fast enough to
regenerate on demand. The full 3000-episode run this project trains on
takes ~25 minutes (domestic) to ~68 minutes (international) end to end
(see results/run_log.csv), which is why the officially tracked
mae_vs_mc/rmse_vs_mc in results/td_learning/<config>/metrics.json come
from that full run, not this one -- this script's output is for the
dashboard chart only, not a replacement for those tracked numbers.

Run manually whenever the dashboard panel's sample needs refreshing:
    python dashboard/precompute_td_vs_mc_samples.py
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.gym_wrapper import AirportSecurityEnv
from agents.td_learning import TDLearningAgent
from agents.heuristic_agent import HeuristicLaneAgent
from train_td_learning import collect_td_and_mc

CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}
SAMPLE_EPISODES = 400  # small enough to finish in minutes; see module docstring
SAMPLE_SEED = 123  # same TRAIN_SEED train_td_learning.py uses, for a comparable (not identical) run
MC_MIN_SAMPLES = 2  # lower than train_td_learning.py's 5 -- fewer episodes means fewer independent returns per state
MAX_POINTS = 300  # plenty for a scatter chart; keeps the CSV small


def generate(config_name: str, config_path: str) -> Path:
    env = AirportSecurityEnv(config_path, obs_type="discrete")
    behavior_policy = HeuristicLaneAgent(max_lanes=env.max_lanes, open_threshold=4, idle_close_min=15.0)
    td_agent = TDLearningAgent(behavior_policy=behavior_policy, alpha=0.1, gamma=0.95)

    print(f"[{config_name}] sampling {SAMPLE_EPISODES} episodes for TD(0) vs MC comparison...")
    _s0, _snapshots, mc_mean, mc_count = collect_td_and_mc(
        env, td_agent, SAMPLE_EPISODES, SAMPLE_SEED, label=f"[{config_name}] td_vs_mc_sample"
    )

    well_sampled = [s for s in mc_mean if mc_count[s] >= MC_MIN_SAMPLES and s in td_agent.V]
    well_sampled.sort(key=lambda s: mc_count[s], reverse=True)
    well_sampled = well_sampled[:MAX_POINTS]

    out_path = Path("results") / "td_learning" / config_name / "td_vs_mc_samples.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["td_value", "mc_value", "mc_count"])
        for s in well_sampled:
            writer.writerow([td_agent.V[s], mc_mean[s], mc_count[s]])

    print(f"[{config_name}] wrote {len(well_sampled)} sampled states to {out_path}")
    return out_path


if __name__ == "__main__":
    for name, path in CONFIGS.items():
        generate(name, path)
