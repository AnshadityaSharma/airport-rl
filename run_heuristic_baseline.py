"""Phase 3 sanity check: run the rule-based HeuristicLaneAgent on both
configs through AirportSecurityEnv.step(), compare it to the Phase 2
"all lanes open, no-op" baseline, and prove save()/load() round-trips --
the same interface Phase 4's tabular agents (and everything after) will
use, and the same one Phase 8's comparison report will call.
"""

import argparse

from env.gym_wrapper import AirportSecurityEnv
from agents.heuristic_agent import HeuristicLaneAgent
from compare_configs import run_fixed_policy
from runner.metrics_table import print_table
from runner.experiment_tracking import track_run

CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}


def run_heuristic(config_path: str, seed: int = 42):
    env = AirportSecurityEnv(config_path, obs_type="continuous")
    agent = HeuristicLaneAgent(max_lanes=env.max_lanes, open_threshold=4, idle_close_min=15.0)
    [episode_result] = agent.evaluate(env, episodes=1, seed=seed)
    return env.sim.summary(), episode_result["total_reward"], episode_result["steps"], agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose-episode", action="store_true",
                         help="also save a per-lane queue-length-over-time plot for one episode")
    args = parser.parse_args()

    results = {}
    for name, path in CONFIGS.items():
        fixed_summary, fixed_reward, fixed_steps = run_fixed_policy(path)
        heur_summary, heur_reward, heur_steps, agent = run_heuristic(path)
        results[name] = {
            "fixed": (fixed_summary, fixed_reward, fixed_steps),
            "heuristic": (heur_summary, heur_reward, heur_steps),
            "agent": agent,
        }

        tracked = track_run(
            agent, name, env_factory=lambda p=path: AirportSecurityEnv(p, obs_type="continuous"),
            episodes=0, eval_seed=42, verbose_episode=args.verbose_episode,
        )
        reloaded = HeuristicLaneAgent(max_lanes=agent.max_lanes)
        reloaded.load(tracked["model_path"])
        assert reloaded.open_threshold == agent.open_threshold
        assert reloaded.idle_close_min == agent.idle_close_min
        print(f"[{name}] saved to {tracked['model_path']} and reloaded successfully "
              f"(open_threshold={reloaded.open_threshold}, idle_close_min={reloaded.idle_close_min})")

    # Domestic vs international, heuristic policy only.
    print_table(
        "Heuristic baseline: domestic vs international",
        ["Domestic", "International"],
        [results["domestic"]["heuristic"][0], results["international"]["heuristic"][0]],
    )
    for name in CONFIGS:
        _, reward, steps = results[name]["heuristic"]
        print(f"{name}: cumulative reward = {reward:.1f} over {steps} steps")

    # Fixed all-open vs heuristic, per config.
    for name in CONFIGS:
        fixed_summary, fixed_reward, fixed_steps = results[name]["fixed"]
        heur_summary, heur_reward, heur_steps = results[name]["heuristic"]
        print_table(
            f"{name.capitalize()}: fixed all-open vs heuristic",
            ["Fixed all-open", "Heuristic"],
            [fixed_summary, heur_summary],
        )
        print(f"Cumulative reward -- fixed: {fixed_reward:.1f}   heuristic: {heur_reward:.1f}")
