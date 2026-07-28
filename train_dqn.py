"""Phase 5: train DQN on domestic and international, using the
continuous state vector encoder (env/state_encoders.py::
continuous_state_vector) instead of the discretized tuples the tabular
methods use. Same episode budget, same tracking pipeline, same
comparison-table format as Phase 4 -- heartbeat logging included from
the start this time (runner/experiment_tracking.py::train_with_heartbeat,
the same helper Q-Learning/SARSA/Monte Carlo already use).
"""

import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.gym_wrapper import AirportSecurityEnv
from agents.dqn import DQNAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.monte_carlo import MonteCarloAgent
from agents.dp_value_iteration import ValueIterationAgent
from agents.dp_policy_iteration import PolicyIterationAgent
from agents.dp_model import DP_STATE_CAVEAT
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
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        hidden_dim=128,
        lr=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.999,
        replay_capacity=50_000,
        batch_size=64,
        min_replay_size=1000,
        target_update_freq=500,
        seed=0,
    )

    print(f"[{name}] training DQN for {TRAIN_EPISODES} episodes...")
    t0 = time.time()
    episode_results = train_with_heartbeat(agent, env, TRAIN_EPISODES, TRAIN_SEED, label=f"[{name}] dqn")
    elapsed = time.time() - t0
    rewards = [r["total_reward"] for r in episode_results]
    print(f"[{name}] done in {elapsed:.1f}s. Replay buffer size: {len(agent.replay_buffer)}. "
          f"Final epsilon: {agent.epsilon:.4f}")
    print(f"[{name}] reward: first-100 avg = {np.mean(rewards[:100]):.1f}, "
          f"last-100 avg = {np.mean(rewards[-100:]):.1f}")

    tracked = track_run(
        agent, name, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="continuous"),
        episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, rewards=rewards, verbose_episode=verbose_episode,
    )

    reloaded = DQNAgent(state_dim=agent.state_dim, n_actions=agent.n_actions)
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
        ax.plot(rewards, alpha=0.25, color="tab:red", label="episode reward")
        smoothed = moving_average(rewards, window=50)
        offset = len(rewards) - len(smoothed)
        ax.plot(range(offset, len(rewards)), smoothed, color="tab:red", linewidth=2, label="50-episode moving avg")
        ax.set_title(f"DQN training reward -- {name}")
        ax.set_xlabel("episode")
        ax.set_ylabel("cumulative reward")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved reward curve plot to {out_path}")


def _load_and_eval(agent, model_path, config_path, obs_type, eval_seed=EVAL_SEED):
    agent.load(model_path)
    env = AirportSecurityEnv(config_path, obs_type=obs_type)
    [result] = agent.evaluate(env, episodes=1, seed=eval_seed)
    return env.sim.summary(), result["total_reward"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose-episode", action="store_true",
                         help="also save a per-lane queue-length-over-time plot for one episode")
    args = parser.parse_args()

    results = {name: train_one_config(name, path, args.verbose_episode) for name, path in CONFIGS.items()}
    plot_reward_curves(results, "results/plots/dqn_reward_curves.png")

    for name, path in CONFIGS.items():
        fixed_summary, fixed_reward, _ = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, _, _ = run_heuristic(path, seed=EVAL_SEED)

        ql_agent = QLearningAgent(max_lanes=1, n_actions=1)
        ql_summary, ql_reward = _load_and_eval(ql_agent, f"results/q_learning/{name}/model.pkl", path, "discrete")

        sarsa_agent = SarsaAgent(max_lanes=1, n_actions=1)
        sarsa_summary, sarsa_reward = _load_and_eval(sarsa_agent, f"results/sarsa/{name}/model.pkl", path, "discrete")

        mc_agent = MonteCarloAgent(max_lanes=1, n_actions=1)
        mc_summary, mc_reward = _load_and_eval(mc_agent, f"results/monte_carlo/{name}/model.pkl", path, "discrete")

        vi_agent = ValueIterationAgent()
        vi_summary, vi_reward = _load_and_eval(vi_agent, f"results/dp_value_iteration/{name}/model.pkl", path, "continuous")

        pi_agent = PolicyIterationAgent()
        pi_summary, pi_reward = _load_and_eval(pi_agent, f"results/dp_policy_iteration/{name}/model.pkl", path, "continuous")

        dqn_summary = results[name]["eval_summary"]
        dqn_reward = results[name]["eval_reward"]

        print_table(
            f"{name.capitalize()}: Phase 4 (7 methods) vs DQN",
            ["Fixed", "Heuristic", "Q-Learning", "SARSA", "Monte Carlo", "Value Iter.", "Policy Iter.", "DQN"],
            [fixed_summary, heur_summary, ql_summary, sarsa_summary, mc_summary, vi_summary, pi_summary, dqn_summary],
            notes=[DP_STATE_CAVEAT],
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   "
              f"Q-Learning: {ql_reward:.1f}   SARSA: {sarsa_reward:.1f}   Monte Carlo: {mc_reward:.1f}   "
              f"Value Iteration: {vi_reward:.1f}   Policy Iteration: {pi_reward:.1f}   DQN: {dqn_reward:.1f}")
