"""Phase 6: multi-armed bandit lane-routing variant (exp_id 15) -- see
agents/bandits.py module docstring for the full design writeup and the
non-stationary-reward caveat. Trains and evaluates all three exploration
strategies (epsilon-greedy, UCB1, Gaussian Thompson Sampling) on domestic
and international, using the same episode budget/seeds as every other
tabular method so results stay comparable.
"""

import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.gym_wrapper import AirportSecurityEnv
from agents.bandits import EpsilonGreedyBanditAgent, UCBBanditAgent, ThompsonSamplingBanditAgent
from compare_configs import run_fixed_policy
from run_heuristic_baseline import run_heuristic
from train_q_learning import TRAIN_EPISODES, EVAL_SEED, TRAIN_SEED
from runner.metrics_table import print_table
from runner.experiment_tracking import track_run, moving_average, train_with_heartbeat

CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}

STRATEGIES = {
    "Epsilon-greedy": (EpsilonGreedyBanditAgent, {"epsilon": 0.1}),
    "UCB1": (UCBBanditAgent, {"c": 2.0}),
    "Thompson Sampling": (ThompsonSamplingBanditAgent, {"prior_std": 200.0}),
}


def train_one(label: str, cls, kwargs: dict, name: str, config_path: str, verbose_episode: bool = False) -> dict:
    env = AirportSecurityEnv(config_path, obs_type="discrete")
    agent = cls(max_lanes=env.max_lanes, seed=0, **kwargs)

    print(f"[{name}] training bandit/{label} for {TRAIN_EPISODES} episodes...")
    t0 = time.time()
    episode_results = train_with_heartbeat(agent, env, TRAIN_EPISODES, TRAIN_SEED, label=f"[{name}] {agent.name}")
    elapsed = time.time() - t0
    rewards = [r["total_reward"] for r in episode_results]
    print(f"[{name}] done in {elapsed:.1f}s. Pulls per lane: {agent.counts}.")
    print(f"[{name}] reward: first-100 avg = {np.mean(rewards[:100]):.1f}, "
          f"last-100 avg = {np.mean(rewards[-100:]):.1f}")

    tracked = track_run(
        agent, name, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="discrete"),
        episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, rewards=rewards, verbose_episode=verbose_episode,
        extra_metadata={
            "note": (
                "Bandit-restricted full env (design confirmed with the user 2026-07-29): "
                "agent only ever emits redirect actions, all lanes held open throughout. "
                "Reward each step is the WHOLE system's shaped reward, not the pulled lane's "
                "isolated outcome, and the environment is non-stationary across a simulated "
                "day (arrival-rate curve) -- not a textbook stationary bandit setting, so "
                "regret/reward curves are expected to be noisier than idealized examples."
            ),
        },
    )

    reloaded = cls(max_lanes=agent.max_lanes, **kwargs)
    reloaded.load(tracked["model_path"])
    print(f"[{name}] saved to {tracked['model_path']} and reloaded successfully")

    return {
        "agent": agent,
        "rewards": rewards,
        "eval_summary": tracked["summary"],
        "eval_reward": tracked["cumulative_reward"],
    }


def plot_reward_curves(all_results: dict, config_name: str, out_path: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"Epsilon-greedy": "tab:blue", "UCB1": "tab:orange", "Thompson Sampling": "tab:green"}
    for label, r in all_results.items():
        rewards = r["rewards"]
        smoothed = moving_average(rewards, window=50)
        offset = len(rewards) - len(smoothed)
        ax.plot(range(offset, len(rewards)), smoothed, color=colors[label], linewidth=2,
                label=f"{label} (50-ep moving avg)")
    ax.set_title(f"Bandit lane-routing strategies -- {config_name}")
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

    for name, path in CONFIGS.items():
        all_results = {
            label: train_one(label, cls, kwargs, name, path, args.verbose_episode)
            for label, (cls, kwargs) in STRATEGIES.items()
        }
        plot_reward_curves(all_results, name, f"results/plots/bandits_{name}_reward_curves.png")

        fixed_summary, fixed_reward, _ = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, _, _ = run_heuristic(path, seed=EVAL_SEED)

        print_table(
            f"{name.capitalize()}: Fixed vs Heuristic vs bandit strategies",
            ["Fixed", "Heuristic"] + list(STRATEGIES.keys()),
            [fixed_summary, heur_summary] + [all_results[label]["eval_summary"] for label in STRATEGIES],
        )
        reward_str = "   ".join(
            f"{label}: {all_results[label]['eval_reward']:.1f}" for label in STRATEGIES
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   {reward_str}")
