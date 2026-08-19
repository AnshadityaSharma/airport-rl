"""Phase 5: train SAC (discrete-action formulation -- see agents/sac.py
module docstring) on domestic and international. Same episode budget
and tracking pipeline as the rest of Phase 5, continuous state vector
encoding. No epsilon schedule: exploration is the policy's own
categorical sampling, and the entropy temperature that governs how much
of that exploration persists is tuned automatically during training
rather than hand-scheduled.
"""

import argparse
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Single-threaded torch, measured 2026-07-29: this agent's tensors are tiny
# (batch 64, hidden 128), so intra-op threading costs more in synchronization
# than it recovers in parallelism -- benchmarked 51.8ms -> 20.7ms per update
# (2.5x faster) just by dropping from 8 threads to 1. It matters even more
# with several training scripts running at once, where N processes x 8 threads
# oversubscribe the CPU. Parallelism here belongs at the process level (run
# several train_*.py at once), not inside each tiny matmul.
torch.set_num_threads(1)

from env.gym_wrapper import AirportSecurityEnv
from agents.sac import SACAgent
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
    agent = SACAgent(
        state_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        hidden_dim=128,
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        gamma=0.95,
        tau=0.005,
        target_entropy_ratio=0.98,
        replay_capacity=50_000,
        batch_size=64,
        min_replay_size=1000,
        seed=0,
    )

    print(f"[{name}] training SAC (discrete) for {TRAIN_EPISODES} episodes...")
    t0 = time.time()
    episode_results = train_with_heartbeat(agent, env, TRAIN_EPISODES, TRAIN_SEED, label=f"[{name}] sac")
    elapsed = time.time() - t0
    rewards = [r["total_reward"] for r in episode_results]
    print(f"[{name}] done in {elapsed:.1f}s. Replay buffer size: {len(agent.replay_buffer)}. "
          f"Final alpha: {agent.log_alpha.exp().item():.4f}")
    print(f"[{name}] reward: first-100 avg = {np.mean(rewards[:100]):.1f}, "
          f"last-100 avg = {np.mean(rewards[-100:]):.1f}")

    tracked = track_run(
        agent, name, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="continuous"),
        episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, rewards=rewards, verbose_episode=verbose_episode,
    )

    reloaded = SACAgent(state_dim=agent.state_dim, n_actions=agent.n_actions)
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
        ax.plot(rewards, alpha=0.25, color="tab:cyan", label="episode reward")
        smoothed = moving_average(rewards, window=50)
        offset = len(rewards) - len(smoothed)
        ax.plot(range(offset, len(rewards)), smoothed, color="tab:cyan", linewidth=2, label="50-episode moving avg")
        ax.set_title(f"SAC (discrete) training reward -- {name}")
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
    plot_reward_curves(results, "results/plots/sac_reward_curves.png")

    for name, path in CONFIGS.items():
        fixed_summary, fixed_reward, _ = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, _, _ = run_heuristic(path, seed=EVAL_SEED)
        sac_summary = results[name]["eval_summary"]
        sac_reward = results[name]["eval_reward"]

        print_table(
            f"{name.capitalize()}: Fixed vs Heuristic vs SAC",
            ["Fixed", "Heuristic", "SAC"],
            [fixed_summary, heur_summary, sac_summary],
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   "
              f"SAC: {sac_reward:.1f}")
