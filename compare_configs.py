"""Phase 2 sanity check: drive both configs through the Gym wrapper with
a fixed 'all lanes open' policy (action=NOOP every step, so no lane is
ever closed and no passenger is ever redirected) and compare metrics
side by side. This exercises reset()/step() end-to-end and confirms
domestic vs. international produce visibly different dynamics before
any RL agent touches the environment.
"""

import argparse

from env.gym_wrapper import AirportSecurityEnv
from agents.fixed_policy_agent import FixedPolicyAgent
from runner.experiment_tracking import track_run

CONFIGS = {
    "domestic": "env/configs/domestic.yaml",
    "international": "env/configs/international.yaml",
}


def run_fixed_policy(config_path: str, seed: int = 42) -> tuple[dict, float, int]:
    env = AirportSecurityEnv(config_path, obs_type="continuous")
    agent = FixedPolicyAgent()
    [result] = agent.evaluate(env, episodes=1, seed=seed)
    return env.sim.summary(), result["total_reward"], result["steps"]


def fmt_pct_dict(d: dict) -> str:
    return ", ".join(f"L{k}={v*100:.0f}%" for k, v in d.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose-episode", action="store_true",
                         help="also save a per-lane queue-length-over-time plot for one episode")
    args = parser.parse_args()

    for name, path in CONFIGS.items():
        agent = FixedPolicyAgent()
        result = track_run(
            agent, name, env_factory=lambda p=path: AirportSecurityEnv(p, obs_type="continuous"),
            episodes=0, eval_seed=42, verbose_episode=args.verbose_episode,
        )
        print(f"[{name}] tracked baseline_fixed run -> {result['model_path']}")

    domestic_summary, domestic_reward, domestic_steps = run_fixed_policy(CONFIGS["domestic"])
    intl_summary, intl_reward, intl_steps = run_fixed_policy(CONFIGS["international"])

    rows = [
        ("Steps taken", domestic_steps, intl_steps, "{}"),
        ("Passengers arrived", domestic_summary["passengers_arrived"], intl_summary["passengers_arrived"], "{}"),
        ("Passengers processed", domestic_summary["passengers_processed"], intl_summary["passengers_processed"], "{}"),
        ("Still in system at end", domestic_summary["passengers_still_in_system"], intl_summary["passengers_still_in_system"], "{}"),
        ("Avg security wait (min)", domestic_summary["avg_security_wait_min"], intl_summary["avg_security_wait_min"], "{:.2f}"),
        ("Avg immigration wait (min)", 0.0, intl_summary.get("avg_immigration_wait_min", 0.0), "{:.2f}"),
        ("Avg TOTAL wait (min)", domestic_summary["avg_wait_time_min"], intl_summary["avg_wait_time_min"], "{:.2f}"),
        ("P95 total wait (min)", domestic_summary["p95_wait_time_min"], intl_summary["p95_wait_time_min"], "{:.2f}"),
        ("Max total wait (min)", domestic_summary["max_wait_time_min"], intl_summary["max_wait_time_min"], "{:.2f}"),
        ("Avg total queue length", domestic_summary["avg_total_queue_length"], intl_summary["avg_total_queue_length"], "{:.2f}"),
        ("Max total queue length", domestic_summary["max_total_queue_length"], intl_summary["max_total_queue_length"], "{}"),
        ("Throughput (pax/hr)", domestic_summary["throughput_per_hour"], intl_summary["throughput_per_hour"], "{:.1f}"),
        ("Crowding violation %", domestic_summary["crowding_violation_pct"], intl_summary["crowding_violation_pct"], "{:.1f}"),
        ("Cumulative reward", domestic_reward, intl_reward, "{:.1f}"),
    ]

    label_w = max(len(r[0]) for r in rows)
    print(f"{'Metric':<{label_w}}  {'Domestic':>15}  {'International':>15}")
    print("-" * (label_w + 36))
    for label, dom_val, intl_val, fmt in rows:
        print(f"{label:<{label_w}}  {fmt.format(dom_val):>15}  {fmt.format(intl_val):>15}")

    print(f"\nDomestic security lane utilization:      {fmt_pct_dict(domestic_summary['lane_utilization'])}")
    print(f"International security lane utilization:  {fmt_pct_dict(intl_summary['lane_utilization'])}")
    print(f"International immigration lane utilization: {fmt_pct_dict(intl_summary.get('immigration_lane_utilization', {}))}")
