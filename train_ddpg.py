"""Phase 5: train DDPG (discrete-action adaptation -- see agents/ddpg.py
module docstring for the non-canonical Gumbel-Softmax caveat) on
domestic and international. Same episode budget and tracking pipeline
as the rest of Phase 5, continuous state vector encoding, epsilon-greedy
exploration schedule matching DQN/Double DQN.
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
# than it recovers in parallelism -- benchmarked 53.1ms -> 14.9ms per update
# (3.6x faster) just by dropping from 8 threads to 1. It matters even more
# with several training scripts running at once, where N processes x 8 threads
# oversubscribe the CPU. Parallelism here belongs at the process level (run
# several train_*.py at once), not inside each tiny matmul.
torch.set_num_threads(1)

from env.gym_wrapper import AirportSecurityEnv
from agents.ddpg import DDPGAgent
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
    agent = DDPGAgent(
        state_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        hidden_dim=128,
        actor_lr=1e-3,
        critic_lr=1e-3,
        gamma=0.95,
        tau=0.005,
        gumbel_tau=1.0,
        replay_capacity=50_000,
        batch_size=64,
        min_replay_size=1000,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.999,
        seed=0,
    )

    print(f"[{name}] training DDPG (discrete adaptation) for {TRAIN_EPISODES} episodes...")
    t0 = time.time()
    episode_results = train_with_heartbeat(agent, env, TRAIN_EPISODES, TRAIN_SEED, label=f"[{name}] ddpg")
    elapsed = time.time() - t0
    rewards = [r["total_reward"] for r in episode_results]
    print(f"[{name}] done in {elapsed:.1f}s. Replay buffer size: {len(agent.replay_buffer)}. "
          f"Final epsilon: {agent.epsilon:.4f}")
    print(f"[{name}] reward: first-100 avg = {np.mean(rewards[:100]):.1f}, "
          f"last-100 avg = {np.mean(rewards[-100:]):.1f}")

    tracked = track_run(
        agent, name, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="continuous"),
        episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, rewards=rewards, verbose_episode=verbose_episode,
        extra_metadata={
            "note": (
                "DDPG here is a non-canonical discrete-action adaptation, not textbook "
                "continuous-control DDPG -- see agents/ddpg.py module docstring. The actor "
                "outputs logits over the discrete actions, related via straight-through "
                "Gumbel-Softmax to a continuous vector the critic can score; exploration is "
                "epsilon-greedy, not continuous action noise. Not apples-to-apples with a "
                "canonical DDPG result without that context."
            ),
        },
    )

    reloaded = DDPGAgent(state_dim=agent.state_dim, n_actions=agent.n_actions)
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
        ax.plot(rewards, alpha=0.25, color="tab:pink", label="episode reward")
        smoothed = moving_average(rewards, window=50)
        offset = len(rewards) - len(smoothed)
        ax.plot(range(offset, len(rewards)), smoothed, color="tab:pink", linewidth=2, label="50-episode moving avg")
        ax.set_title(f"DDPG (discrete adaptation) training reward -- {name}")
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
    plot_reward_curves(results, "results/plots/ddpg_reward_curves.png")

    for name, path in CONFIGS.items():
        fixed_summary, fixed_reward, _ = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, _, _ = run_heuristic(path, seed=EVAL_SEED)
        ddpg_summary = results[name]["eval_summary"]
        ddpg_reward = results[name]["eval_reward"]

        print_table(
            f"{name.capitalize()}: Fixed vs Heuristic vs DDPG (discrete adaptation)",
            ["Fixed", "Heuristic", "DDPG"],
            [fixed_summary, heur_summary, ddpg_summary],
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   "
              f"DDPG: {ddpg_reward:.1f}")
