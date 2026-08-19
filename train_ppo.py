"""Phase 5: train PPO on domestic and international. Same episode
budget and tracking pipeline as the rest of Phase 5, continuous state
vector encoding. PPO's "episode" already does several gradient epochs
internally per env-episode (agents/ppo.py::PPOAgent._ppo_update), so
train_with_heartbeat's one-call-per-episode shape still applies exactly
as it does for every other agent.
"""

import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.gym_wrapper import AirportSecurityEnv
from agents.ppo import PPOAgent
from compare_configs import run_fixed_policy
from run_heuristic_baseline import run_heuristic
from train_q_learning import TRAIN_EPISODES, EVAL_SEED, TRAIN_SEED
from runner.metrics_table import print_table
from runner.experiment_tracking import track_run, moving_average, train_with_heartbeat

CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}


def train_one_config(name: str, config_path: str, verbose_episode: bool = False) -> dict:
    env = AirportSecurityEnv(config_path, obs_type="continuous")
    agent = PPOAgent(
        state_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        hidden_dim=128,
        lr=3e-4,
        gamma=0.95,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        epochs=4,
        minibatch_size=32,
        value_coef=0.5,
        entropy_coef=0.01,
        seed=0,
    )

    print(f"[{name}] training PPO for {TRAIN_EPISODES} episodes...")
    t0 = time.time()
    episode_results = train_with_heartbeat(agent, env, TRAIN_EPISODES, TRAIN_SEED, label=f"[{name}] ppo")
    elapsed = time.time() - t0
    rewards = [r["total_reward"] for r in episode_results]
    print(f"[{name}] done in {elapsed:.1f}s.")
    print(f"[{name}] reward: first-100 avg = {np.mean(rewards[:100]):.1f}, "
          f"last-100 avg = {np.mean(rewards[-100:]):.1f}")

    tracked = track_run(
        agent, name, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="continuous"),
        episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, rewards=rewards, verbose_episode=verbose_episode,
    )

    reloaded = PPOAgent(state_dim=agent.state_dim, n_actions=agent.n_actions)
    reloaded.load(tracked["model_path"])
    print(f"[{name}] saved to {tracked['model_path']} and reloaded successfully")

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
        ax.plot(rewards, alpha=0.25, color="tab:brown", label="episode reward")
        smoothed = moving_average(rewards, window=50)
        offset = len(rewards) - len(smoothed)
        ax.plot(range(offset, len(rewards)), smoothed, color="tab:brown", linewidth=2, label="50-episode moving avg")
        ax.set_title(f"PPO training reward -- {name}")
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
    plot_reward_curves(results, "results/plots/ppo_reward_curves.png")

    for name, path in CONFIGS.items():
        fixed_summary, fixed_reward, _ = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, _, _ = run_heuristic(path, seed=EVAL_SEED)
        ppo_summary = results[name]["eval_summary"]
        ppo_reward = results[name]["eval_reward"]

        print_table(
            f"{name.capitalize()}: Fixed vs Heuristic vs PPO",
            ["Fixed", "Heuristic", "PPO"],
            [fixed_summary, heur_summary, ppo_summary],
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   "
              f"PPO: {ppo_reward:.1f}")
