"""Phase 4: train tabular Q-Learning on domestic and international
separately, plot the reward curve for each, evaluate the trained agents,
and extend the Phase 3 comparison table with a Q-Learning column.

Every run is tracked through runner/experiment_tracking.py (model, per-
config reward curve, metrics.json, run_log.csv row) with no special-
casing -- the same call every other algorithm's training script makes.
"""

import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.gym_wrapper import AirportSecurityEnv
from agents.q_learning import QLearningAgent
from compare_configs import run_fixed_policy
from run_heuristic_baseline import run_heuristic
from runner.metrics_table import print_table
from runner.experiment_tracking import track_run, moving_average, train_with_heartbeat

CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}
TRAIN_EPISODES = 3000
EVAL_SEED = 42
TRAIN_SEED = 123


def train_one_config(name: str, config_path: str, verbose_episode: bool = False) -> dict:
    env = AirportSecurityEnv(config_path, obs_type="discrete")
    agent = QLearningAgent(
        max_lanes=env.max_lanes,
        n_actions=env.action_space.n,
        alpha=0.1,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.999,
        seed=0,
    )

    print(f"[{name}] training Q-Learning for {TRAIN_EPISODES} episodes...")
    t0 = time.time()
    episode_results = train_with_heartbeat(agent, env, TRAIN_EPISODES, TRAIN_SEED, label=f"[{name}] q_learning")
    elapsed = time.time() - t0
    rewards = [r["total_reward"] for r in episode_results]
    print(f"[{name}] done in {elapsed:.1f}s. Unique states visited: {len(agent.q_table)}. "
          f"Final epsilon: {agent.epsilon:.4f}")
    print(f"[{name}] reward: first-100 avg = {np.mean(rewards[:100]):.1f}, "
          f"last-100 avg = {np.mean(rewards[-100:]):.1f}")

    tracked = track_run(
        agent, name, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="discrete"),
        episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, rewards=rewards, verbose_episode=verbose_episode,
    )

    reloaded = QLearningAgent(max_lanes=agent.max_lanes, n_actions=agent.n_actions)
    reloaded.load(tracked["model_path"])
    assert len(reloaded.q_table) == len(agent.q_table)
    sample_state = next(iter(agent.q_table))
    assert np.array_equal(reloaded.q_table[sample_state], agent.q_table[sample_state])
    print(f"[{name}] saved to {tracked['model_path']} and reloaded successfully "
          f"({len(reloaded.q_table)} states, sample Q-values match)")

    return {
        "agent": agent,
        "rewards": rewards,
        "eval_summary": tracked["summary"],
        "eval_reward": tracked["cumulative_reward"],
    }


def plot_reward_curves(results: dict, out_path: str):
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, r) in zip(axes, results.items()):
        rewards = r["rewards"]
        ax.plot(rewards, alpha=0.25, color="tab:blue", label="episode reward")
        smoothed = moving_average(rewards, window=50)
        offset = len(rewards) - len(smoothed)
        ax.plot(range(offset, len(rewards)), smoothed, color="tab:blue", linewidth=2, label="50-episode moving avg")
        ax.set_title(f"Q-Learning training reward -- {name}")
        ax.set_xlabel("episode")
        ax.set_ylabel("cumulative reward")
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

    results = {name: train_one_config(name, path, args.verbose_episode) for name, path in CONFIGS.items()}
    plot_reward_curves(results, "results/plots/q_learning_reward_curves.png")

    for name, path in CONFIGS.items():
        fixed_summary, fixed_reward, fixed_steps = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, heur_steps, _ = run_heuristic(path, seed=EVAL_SEED)
        ql_summary = results[name]["eval_summary"]
        ql_reward = results[name]["eval_reward"]

        print_table(
            f"{name.capitalize()}: fixed all-open vs heuristic vs Q-Learning",
            ["Fixed all-open", "Heuristic", "Q-Learning"],
            [fixed_summary, heur_summary, ql_summary],
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   "
              f"Q-Learning: {ql_reward:.1f}")
