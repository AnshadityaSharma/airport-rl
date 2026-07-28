"""Phase 4: plain TD(0) prediction, evaluating the heuristic baseline's
policy (not learning a new one). Same discretized state encoder and
episode budget as SARSA/Q-Learning/Monte Carlo.

Validates its learned V(s) against an independent first-visit Monte
Carlo estimate of V^pi(s) computed from the SAME trajectories -- the
return-based ground truth every other tabular method's design already
relies on (unlike DP, TD(0) prediction only ever needs to sample
transitions online, no transition model required).

Once tracked, this closes out Phase 4 (all tabular methods) -- the
__main__ block below prints the full 7-way comparison (fixed,
heuristic, Q-Learning, SARSA, Monte Carlo, Value Iteration, Policy
Iteration) for both configs, loading each already-trained model from
its tracked results/<algorithm>/<config>/ folder rather than retraining.
"""

import argparse
import time
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.gym_wrapper import AirportSecurityEnv
from agents.td_learning import TDLearningAgent
from agents.heuristic_agent import HeuristicLaneAgent
from agents.base_agent import BaseAgent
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
from runner.experiment_tracking import track_run, run_dir, log_heartbeat

CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}
S0_SNAPSHOT_INTERVAL = 50
MC_MIN_SAMPLES = 5  # only compare TD vs MC on states with at least this many independent returns


def collect_td_and_mc(env, td_agent: TDLearningAgent, episodes: int, seed: int, label: str = "td_learning"):
    """Single pass: TD(0) learns online while the SAME trajectories feed
    a first-visit MC return estimate per state, for cross-validation.
    """
    episode_seeds = BaseAgent._episode_seeds(episodes, seed)
    mc_sum: dict = defaultdict(float)
    mc_count: dict = defaultdict(int)
    s0 = None
    s0_snapshots = []  # (episode_index, V(s0)) -- s0 is deterministic (fresh day, all lanes open, empty queues)

    t0 = time.time()
    for ep_idx, ep_seed in enumerate(episode_seeds):
        state, info = env.reset(seed=ep_seed)
        td_agent.on_episode_start(info)
        if s0 is None:
            s0 = state
        trajectory = []
        done = False
        while not done:
            action = td_agent.select_action(state, info)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            td_agent.update(state, action, reward, next_state, done, info)
            trajectory.append((state, reward))
            state = next_state

        first_occurrence = {}
        for idx, (s, _r) in enumerate(trajectory):
            if s not in first_occurrence:
                first_occurrence[s] = idx
        g = 0.0
        for t in range(len(trajectory) - 1, -1, -1):
            s, r = trajectory[t]
            g = r + td_agent.gamma * g
            if first_occurrence[s] == t:
                mc_sum[s] += g
                mc_count[s] += 1

        if (ep_idx + 1) % S0_SNAPSHOT_INTERVAL == 0:
            s0_snapshots.append((ep_idx + 1, td_agent.V[s0]))

        log_heartbeat(label, ep_idx + 1, episodes, t0)

    mc_mean = {s: mc_sum[s] / mc_count[s] for s in mc_sum}
    return s0, s0_snapshots, mc_mean, mc_count


def plot_s0_convergence(s0_snapshots, mc_true_value: float, out_path, config_name: str):
    episodes_x = [e for e, _ in s0_snapshots]
    values_y = [v for _, v in s0_snapshots]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(episodes_x, values_y, color="tab:cyan", marker="o", markersize=3, label="TD(0) estimate of V(s0)")
    ax.axhline(mc_true_value, color="black", linestyle="--", label=f"first-visit MC reference ({mc_true_value:.1f})")
    ax.set_xlabel("episode")
    ax.set_ylabel("V(s0) -- start-of-day state")
    ax.set_title(f"TD(0) value convergence -- {config_name}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_td_for_config(name: str, config_path: str, verbose_episode: bool = False) -> dict:
    env = AirportSecurityEnv(config_path, obs_type="discrete")
    behavior_policy = HeuristicLaneAgent(max_lanes=env.max_lanes, open_threshold=4, idle_close_min=15.0)
    td_agent = TDLearningAgent(behavior_policy=behavior_policy, alpha=0.1, gamma=0.95)

    print(f"[{name}] running TD(0) prediction for {TRAIN_EPISODES} episodes (evaluating the heuristic policy)...")
    t0 = time.time()
    s0, s0_snapshots, mc_mean, mc_count = collect_td_and_mc(
        env, td_agent, TRAIN_EPISODES, TRAIN_SEED, label=f"[{name}] td_learning"
    )
    elapsed = time.time() - t0
    print(f"[{name}] done in {elapsed:.1f}s. States with a TD estimate: {len(td_agent.V)}. "
          f"States with an MC reference: {len(mc_mean)}.")

    well_sampled = [s for s in mc_mean if mc_count[s] >= MC_MIN_SAMPLES and s in td_agent.V]
    errors = np.array([td_agent.V[s] - mc_mean[s] for s in well_sampled])
    mae = float(np.mean(np.abs(errors))) if len(errors) else float("nan")
    rmse = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else float("nan")
    s0_td_value = td_agent.V[s0]
    s0_mc_value = mc_mean.get(s0, float("nan"))
    s0_samples = mc_count.get(s0, 0)
    print(f"[{name}] validation vs first-visit MC (states with >= {MC_MIN_SAMPLES} independent returns): "
          f"n={len(well_sampled)}, MAE={mae:.2f}, RMSE={rmse:.2f}")
    print(f"[{name}] V(start-of-day state): TD={s0_td_value:.2f}  MC(n={s0_samples})={s0_mc_value:.2f}")

    plot_path = run_dir(td_agent.name, name) / "value_convergence.png"
    plot_s0_convergence(s0_snapshots, s0_mc_value, plot_path, name)

    tracked = track_run(
        td_agent, name, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="discrete"),
        episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, verbose_episode=verbose_episode,
        extra_metadata={
            "note": (
                "TD(0) prediction, not control -- evaluates the heuristic baseline's "
                "fixed policy rather than learning its own. 'cumulative_reward' below "
                "is the heuristic's own evaluation reward (TD just replays its actions "
                "for this seed), included for reference, not a measure of TD(0)'s own "
                "decision quality -- TD(0) has no decisions, only value estimates."
            ),
            "n_states_with_td_estimate": len(td_agent.V),
            "n_states_with_mc_reference": len(mc_mean),
            "mc_min_samples_threshold": MC_MIN_SAMPLES,
            "n_states_compared": len(well_sampled),
            "mae_vs_mc": mae,
            "rmse_vs_mc": rmse,
            "s0_td_value": s0_td_value,
            "s0_mc_value": s0_mc_value,
            "s0_mc_samples": s0_samples,
        },
    )
    return {"agent": td_agent, "tracked": tracked, "mae": mae, "rmse": rmse, "n_compared": len(well_sampled)}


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

    td_results = {name: run_td_for_config(name, path, args.verbose_episode) for name, path in CONFIGS.items()}

    print("\n" + "=" * 80)
    print("PHASE 4 COMPLETE -- full tabular-methods comparison")
    print("=" * 80)

    for name, path in CONFIGS.items():
        fixed_summary, fixed_reward, _ = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, _, _ = run_heuristic(path, seed=EVAL_SEED)

        ql_env = AirportSecurityEnv(path, obs_type="discrete")
        ql_agent = QLearningAgent(max_lanes=ql_env.max_lanes, n_actions=ql_env.action_space.n)
        ql_summary, ql_reward = _load_and_eval(ql_agent, f"results/q_learning/{name}/model.pkl", path, "discrete")

        sarsa_env = AirportSecurityEnv(path, obs_type="discrete")
        sarsa_agent = SarsaAgent(max_lanes=sarsa_env.max_lanes, n_actions=sarsa_env.action_space.n)
        sarsa_summary, sarsa_reward = _load_and_eval(sarsa_agent, f"results/sarsa/{name}/model.pkl", path, "discrete")

        mc_env = AirportSecurityEnv(path, obs_type="discrete")
        mc_agent = MonteCarloAgent(max_lanes=mc_env.max_lanes, n_actions=mc_env.action_space.n)
        mc_summary, mc_reward = _load_and_eval(mc_agent, f"results/monte_carlo/{name}/model.pkl", path, "discrete")

        vi_agent = ValueIterationAgent()
        vi_summary, vi_reward = _load_and_eval(vi_agent, f"results/dp_value_iteration/{name}/model.pkl", path, "continuous")

        pi_agent = PolicyIterationAgent()
        pi_summary, pi_reward = _load_and_eval(pi_agent, f"results/dp_policy_iteration/{name}/model.pkl", path, "continuous")

        print_table(
            f"{name.capitalize()}: full Phase 4 tabular comparison",
            ["Fixed", "Heuristic", "Q-Learning", "SARSA", "Monte Carlo", "Value Iter.", "Policy Iter."],
            [fixed_summary, heur_summary, ql_summary, sarsa_summary, mc_summary, vi_summary, pi_summary],
            notes=[DP_STATE_CAVEAT],
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   "
              f"Q-Learning: {ql_reward:.1f}   SARSA: {sarsa_reward:.1f}   Monte Carlo: {mc_reward:.1f}   "
              f"Value Iteration: {vi_reward:.1f}   Policy Iteration: {pi_reward:.1f}")

        td = td_results[name]
        print(f"TD(0) prediction of the heuristic's value (not a control method, not in the table above): "
              f"MAE={td['mae']:.2f}, RMSE={td['rmse']:.2f} vs first-visit MC over {td['n_compared']} well-sampled states")
