"""Phase 4: tabular Value Iteration and Policy Iteration. One
certainty-equivalence model is collected per config (random-action
rollouts against the real simulator) and BOTH algorithms are solved
against that identical model -- isolates the VI-vs-PI comparison from
any difference in sampled data, and avoids paying the (expensive)
data-collection cost twice.

IMPORTANT: DP operates on a compressed, DP-only state encoding
(env/state_encoders.py::dp_state) fit from a certainty-equivalence model
covering only empirically reachable states -- NOT the same state space
Q-Learning/SARSA/Monte Carlo use. DP numbers in the comparison table
below are not apples-to-apples with the other tabular methods without
that caveat -- see agents/dp_model.py::DP_STATE_CAVEAT, which is also
written into every DP run's metrics.json.
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.gym_wrapper import AirportSecurityEnv
from agents.dp_value_iteration import ValueIterationAgent
from agents.dp_policy_iteration import PolicyIterationAgent
from agents.dp_model import collect_transitions, DP_STATE_CAVEAT
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.monte_carlo import MonteCarloAgent
from compare_configs import run_fixed_policy
from run_heuristic_baseline import run_heuristic
from train_q_learning import TRAIN_EPISODES, EVAL_SEED, TRAIN_SEED
from runner.metrics_table import print_table
from runner.experiment_tracking import track_run, run_dir, capture_verbose_episode, save_verbose_episode_plot

CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}
DP_AGENT_CLASSES = [ValueIterationAgent, PolicyIterationAgent]


def plot_convergence(agent, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(agent.convergence_curve, marker="o", markersize=3, color="tab:red")
    if agent.convergence_log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel(agent.convergence_ylabel)
    ax.set_title(f"{agent.name} convergence")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_dp_for_config(name: str, config_path: str, verbose_episode: bool = False) -> dict:
    env = AirportSecurityEnv(config_path, obs_type="continuous")  # obs_type unused by DP -- it reads info["raw_state"]

    print(f"[{name}] collecting {TRAIN_EPISODES} random-policy episodes to fit the certainty-equivalence model...")
    t0 = time.time()
    model = collect_transitions(env, episodes=TRAIN_EPISODES, seed=TRAIN_SEED, label=f"[{name}] dp_model_collection")
    elapsed = time.time() - t0
    print(f"[{name}] collected in {elapsed:.1f}s. dp_state() states discovered: {len(model.states)}")

    results = {}
    for AgentCls in DP_AGENT_CLASSES:
        agent = AgentCls(gamma=0.95)
        agent.fit_from_model(model)

        tracked = track_run(
            agent, name, env_factory=lambda: AirportSecurityEnv(config_path, obs_type="continuous"),
            episodes=TRAIN_EPISODES, eval_seed=EVAL_SEED, verbose_episode=verbose_episode,
            extra_metadata={
                "state_space_caveat": DP_STATE_CAVEAT,
                "n_states_modeled": agent.n_states_modeled,
                "convergence_iterations": len(agent.convergence_curve),
            },
        )

        curve_path = run_dir(agent.name, name) / "convergence.png"
        plot_convergence(agent, curve_path)

        print(f"[{name}] {agent.name}: {agent.n_states_modeled} states modeled, "
              f"converged in {len(agent.convergence_curve)} iterations, "
              f"eval reward={tracked['cumulative_reward']:.1f}")
        results[agent.name] = {"agent": agent, "tracked": tracked}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose-episode", action="store_true",
                         help="also save a per-lane queue-length-over-time plot for one episode")
    args = parser.parse_args()

    print(f"*** {DP_STATE_CAVEAT} ***\n")

    all_results = {name: run_dp_for_config(name, path, args.verbose_episode) for name, path in CONFIGS.items()}

    for name, path in CONFIGS.items():
        fixed_summary, fixed_reward, _ = run_fixed_policy(path, seed=EVAL_SEED)
        heur_summary, heur_reward, _, _ = run_heuristic(path, seed=EVAL_SEED)

        ql_env = AirportSecurityEnv(path, obs_type="discrete")
        ql_agent = QLearningAgent(max_lanes=ql_env.max_lanes, n_actions=ql_env.action_space.n)
        ql_agent.load(f"results/q_learning/{name}/model.pkl")
        [ql_result] = ql_agent.evaluate(ql_env, episodes=1, seed=EVAL_SEED)
        ql_summary = ql_env.sim.summary()

        sarsa_env = AirportSecurityEnv(path, obs_type="discrete")
        sarsa_agent = SarsaAgent(max_lanes=sarsa_env.max_lanes, n_actions=sarsa_env.action_space.n)
        sarsa_agent.load(f"results/sarsa/{name}/model.pkl")
        [sarsa_result] = sarsa_agent.evaluate(sarsa_env, episodes=1, seed=EVAL_SEED)
        sarsa_summary = sarsa_env.sim.summary()

        mc_env = AirportSecurityEnv(path, obs_type="discrete")
        mc_agent = MonteCarloAgent(max_lanes=mc_env.max_lanes, n_actions=mc_env.action_space.n)
        mc_agent.load(f"results/monte_carlo/{name}/model.pkl")
        [mc_result] = mc_agent.evaluate(mc_env, episodes=1, seed=EVAL_SEED)
        mc_summary = mc_env.sim.summary()

        vi_tracked = all_results[name]["dp_value_iteration"]["tracked"]
        pi_tracked = all_results[name]["dp_policy_iteration"]["tracked"]

        print_table(
            f"{name.capitalize()}: fixed vs heuristic vs QL vs SARSA vs MC vs DP "
            f"(DP uses a compressed state space -- see caveat above)",
            ["Fixed", "Heuristic", "Q-Learning", "SARSA", "Monte Carlo", "Value Iter.", "Policy Iter."],
            [fixed_summary, heur_summary, ql_summary, sarsa_summary, mc_summary,
             vi_tracked["summary"], pi_tracked["summary"]],
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}   "
              f"Q-Learning: {ql_result['total_reward']:.1f}   SARSA: {sarsa_result['total_reward']:.1f}   "
              f"Monte Carlo: {mc_result['total_reward']:.1f}   "
              f"Value Iteration: {vi_tracked['cumulative_reward']:.1f}   "
              f"Policy Iteration: {pi_tracked['cumulative_reward']:.1f}")
