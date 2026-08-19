"""Phase 6: Dyna-Q planning-step comparison (exp_id 17) -- see
agents/dyna_q.py module docstring for the model/planning design.
Compares planning_steps in {0, 5, 20, 50} on both configs: 0 is the
built-in sanity check (identical to plain Q-Learning), and increasing
values show whether replaying already-collected experience through a
learned model lets the agent reach comparable Q-values with the same
number of REAL environment episodes. Each planning_steps value is
tracked under its own config label (e.g. "domestic_planning5"), same
agent.name="dyna" throughout -- the precedent train_q_learning_extended.py
already set for a hyperparameter variant of an existing algorithm.
"""

import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.gym_wrapper import AirportSecurityEnv
from agents.dyna_q import DynaQAgent
from compare_configs import run_fixed_policy
from run_heuristic_baseline import run_heuristic
from train_q_learning import TRAIN_EPISODES, EVAL_SEED, TRAIN_SEED
from runner.metrics_table import print_table
from runner.experiment_tracking import track_run, moving_average, train_with_heartbeat

BASE_CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}
PLANNING_STEPS = [0, 5, 20, 50]


def train_one(name: str, config_path: str, planning_steps: int, verbose_episode: bool = False) -> dict:
    env = AirportSecurityEnv(config_path, obs_type="discrete")
    agent = DynaQAgent(
        max_lanes=env.max_lanes,
        n_actions=env.action_space.n,
        planning_steps=planning_steps,
        alpha=0.1,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.999,
        seed=0,
    )

    label = f"{name}_planning{planning_steps}"
    print(f"[{label}] training Dyna-Q for {TRAIN_EPISODES} episodes (planning_steps={planning_steps})...")
    t0 = time.time()
    episode_results = train_with_heartbeat(agent, env, TRAIN_EPISODES, TRAIN_SEED, label=f"[{label}] dyna")
    elapsed = time.time() - t0
    rewards = [r["total_reward"] for r in episode_results]
    print(f"[{label}] done in {elapsed:.1f}s. Unique states visited: {len(agent.q_table)}. "
          f"Model size: {len(agent.model)}.")
    print(f"[{label}] reward: first-100 avg = {np.mean(rewards[:100]):.1f}, "
          f"last-100 avg = {np.mean(rewards[-100:]):.1f}")

    tracked = track_run(
        agent, label, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="discrete"),
        episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, rewards=rewards, verbose_episode=verbose_episode,
        extra_metadata={"planning_steps": planning_steps},
    )

    reloaded = DynaQAgent(max_lanes=agent.max_lanes, n_actions=agent.n_actions)
    reloaded.load(tracked["model_path"])
    print(f"[{label}] saved to {tracked['model_path']} and reloaded successfully")

    return {
        "agent": agent,
        "rewards": rewards,
        "eval_summary": tracked["summary"],
        "eval_reward": tracked["cumulative_reward"],
    }


def plot_reward_curves(all_results: dict, config_name: str, out_path: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(PLANNING_STEPS)))
    for planning_steps, color in zip(PLANNING_STEPS, colors):
        rewards = all_results[planning_steps]["rewards"]
        smoothed = moving_average(rewards, window=50)
        offset = len(rewards) - len(smoothed)
        ax.plot(range(offset, len(rewards)), smoothed, color=color, linewidth=2,
                label=f"planning_steps={planning_steps}")
    ax.set_title(f"Dyna-Q planning-step comparison -- {config_name}")
    ax.set_xlabel("episode")
    ax.set_ylabel("cumulative reward (50-episode moving avg)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved reward curve plot to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose-episode", action="store_true",
                         help="also save a per-lane queue-length-over-time plot for one episode")
    args = parser.parse_args()

    for name, path in BASE_CONFIGS.items():
        all_results = {
            planning_steps: train_one(name, path, planning_steps, args.verbose_episode)
            for planning_steps in PLANNING_STEPS
        }
        plot_reward_curves(all_results, name, f"results/plots/dyna_{name}_planning_comparison.png")

        fixed_summary, fixed_reward, _ = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, _, _ = run_heuristic(path, seed=EVAL_SEED)

        col_labels = ["Fixed", "Heuristic"] + [f"Dyna(n={p})" for p in PLANNING_STEPS]
        summaries = [fixed_summary, heur_summary] + [all_results[p]["eval_summary"] for p in PLANNING_STEPS]
        print_table(f"{name.capitalize()}: Fixed vs Heuristic vs Dyna-Q planning steps", col_labels, summaries)

        reward_str = "   ".join(f"n={p}: {all_results[p]['eval_reward']:.1f}" for p in PLANNING_STEPS)
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   {reward_str}")
