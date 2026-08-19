"""Shared experiment tracking, used identically by every algorithm.

Layout:
    results/<algorithm>/<config>/model<ext>       -- saved via agent.save()
    results/<algorithm>/<config>/metrics.json     -- this run's summary
    results/<algorithm>/<config>/reward_curve.png -- if the agent trained
    results/<algorithm>/<config>/verbose_episode_queues.png -- if requested
    results/run_log.csv                           -- one row per run, ever

`algorithm` is always `agent.name`, and `agent.name` is always a key in
SYLLABUS_EXP_ID -- that's what lets a brand new algorithm plug into this
file with zero special-casing: give the agent a `name` matching a row in
the mapping below, and call track_run(). Nothing here branches on which
algorithm it is.
"""

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
LOG_PATH = RESULTS_DIR / "run_log.csv"

LOG_FIELDS = [
    "exp_id", "algorithm", "config", "episodes", "seed", "timestamp",
    "avg_total_wait_min", "avg_queue_length", "throughput_per_hour",
    "avg_lane_utilization_pct", "cumulative_reward",
    "security_crowding_pct", "immigration_crowding_pct",
    "reward_curve_path", "model_path",
]

# Course syllabus item -> exp_id, confirmed with the user 2026-07-27 (see
# memory: syllabus-exp-id-mapping). Item 2 (DP umbrella), 18 (Mario), and
# 20 (final Phase-8 comparison) are intentionally absent -- they don't log
# individual rows. Baselines get non-numeric ids. Never guess an entry
# that isn't here -- add it only once the mapping is confirmed.
SYLLABUS_EXP_ID = {
    "baseline_fixed": "baseline_fixed",
    "baseline_heuristic": "baseline_heuristic",
    "monte_carlo": 3,
    "td_learning": 4,
    "dp_value_iteration": 5,
    "dp_policy_iteration": 6,
    "sarsa": 7,
    "q_learning": 8,
    "dqn": 9,
    "double_dqn": 10,
    "reinforce": 11,
    "actor_critic": 12,
    "ppo": 13,
    "ddpg": 14,
    "bandits": 15,
    # Three exploration-strategy variants of the same syllabus item (15,
    # bandits) -- each needs its own results/<name>/<config>/ folder (hence
    # a distinct agent.name), but they all log under the same exp_id, the
    # same way q_learning/international_extended reuses exp_id 8.
    "bandit_epsilon_greedy": 15,
    "bandit_ucb": 15,
    "bandit_thompson": 15,
    "td0_vs_mc": 16,
    "dyna": 17,
    "sac": 19,
}


def log_heartbeat(label: str, i: int, total: int, t0: float, interval: int = 100) -> None:
    """Flushed, timestamped progress line, so a slow or stalled background
    run is diagnosable from its output file alone -- compare the last
    line's timestamp against the current time; if it's frozen while wall
    clock keeps moving, something is stuck. Without this, telling a slow
    run apart from a hung one requires polling CPU/filesystem state
    externally (as happened diagnosing the TD(0) international stall).

    Call every iteration (i = 1, 2, ..., total) -- only prints on
    multiples of `interval` and on the final iteration, so a 3000-episode
    run logs ~30 lines by default instead of 3000.
    """
    if i != total and i % interval != 0:
        return
    elapsed = time.time() - t0
    avg = elapsed / i if i else 0.0
    eta = avg * (total - i)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {label}: {i}/{total} ({100 * i / total:.1f}%) "
          f"elapsed={elapsed:.1f}s avg={avg * 1000:.0f}ms/ep eta={eta:.1f}s", flush=True)


def train_with_heartbeat(agent, env, episodes: int, seed, label: str, interval: int = 100) -> list:
    """Equivalent to agent.train(env, episodes=episodes, seed=seed), but
    loops one episode at a time so log_heartbeat can report progress
    between episodes. Numpy's Generator is prefix-stable, so replaying the
    same seed sequence one episode at a time reproduces identical results
    to a single agent.train(episodes=episodes, seed=seed) call -- this is
    not an approximation of the original training run, it's the same run.
    """
    from agents.base_agent import BaseAgent  # local import: avoid a module-load cycle

    episode_seeds = BaseAgent._episode_seeds(episodes, seed)
    results = []
    t0 = time.time()
    for i, ep_seed in enumerate(episode_seeds, start=1):
        [result] = agent.train(env, episodes=1, seed=ep_seed)
        results.append(result)
        log_heartbeat(label, i, episodes, t0, interval=interval)
    return results


def exp_id_for(algorithm: str):
    if algorithm not in SYLLABUS_EXP_ID:
        raise KeyError(
            f"No exp_id mapping for algorithm={algorithm!r}. Add it to "
            f"SYLLABUS_EXP_ID (see memory: syllabus-exp-id-mapping) -- never guess one."
        )
    return SYLLABUS_EXP_ID[algorithm]


def run_dir(algorithm: str, config: str) -> Path:
    d = RESULTS_DIR / algorithm / config
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_metrics_json(algorithm: str, config: str, metrics: dict) -> Path:
    path = run_dir(algorithm, config) / "metrics.json"
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    return path


def moving_average(values: list[float], window: int = 50) -> np.ndarray:
    if len(values) < window:
        return np.array(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def save_reward_curve(algorithm: str, config: str, rewards: list[float], window: int = 50) -> Optional[Path]:
    if not rewards:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rewards, alpha=0.25, color="tab:blue", label="episode reward")
    smoothed = moving_average(rewards, window=window)
    if len(smoothed):
        offset = len(rewards) - len(smoothed)
        ax.plot(range(offset, len(rewards)), smoothed, color="tab:blue", linewidth=2,
                 label=f"{window}-episode moving avg")
    ax.set_title(f"{algorithm} training reward -- {config}")
    ax.set_xlabel("episode")
    ax.set_ylabel("cumulative reward")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = run_dir(algorithm, config) / "reward_curve.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def capture_verbose_episode(env, agent, seed: Optional[int] = None):
    """Run one episode with the agent's current (greedy/evaluate-mode)
    policy, recording per-lane security queue length at every decision
    step. Works for any BaseAgent -- it's just reset/select_action/step.
    """
    state, info = env.reset(seed=seed)
    agent.on_episode_start(info)
    times = [info["raw_state"]["time_now"]]
    queues = [list(info["raw_state"]["queue_lengths"])]
    done = False
    while not done:
        action = agent.select_action(state, info)
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        times.append(info["raw_state"]["time_now"])
        queues.append(list(info["raw_state"]["queue_lengths"]))
    return times, queues


def save_verbose_episode_plot(algorithm: str, config: str, times: list[float], queues: list[list[int]]) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    n_lanes = len(queues[0]) if queues else 0
    for lane_id in range(n_lanes):
        ax.plot(times, [step[lane_id] for step in queues], label=f"lane {lane_id}")
    ax.set_title(f"{algorithm} -- {config}: queue length per lane over one episode")
    ax.set_xlabel("simulated time (min)")
    ax.set_ylabel("queue length")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = run_dir(algorithm, config) / "verbose_episode_queues.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def log_run(
    algorithm: str,
    config: str,
    episodes: int,
    seed,
    summary: dict,
    cumulative_reward: float,
    reward_curve_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lane_util = summary.get("lane_utilization", {})
    avg_util_pct = float(np.mean(list(lane_util.values())) * 100) if lane_util else 0.0
    row = {
        "exp_id": exp_id_for(algorithm),
        "algorithm": algorithm,
        "config": config,
        "episodes": episodes,
        "seed": seed if seed is not None else "",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "avg_total_wait_min": round(summary.get("avg_wait_time_min", 0.0), 4),
        "avg_queue_length": round(summary.get("avg_total_queue_length", 0.0), 4),
        "throughput_per_hour": round(summary.get("throughput_per_hour", 0.0), 4),
        "avg_lane_utilization_pct": round(avg_util_pct, 4),
        "cumulative_reward": round(cumulative_reward, 4),
        "security_crowding_pct": round(summary.get("crowding_violation_pct", 0.0), 4),
        "immigration_crowding_pct": round(summary.get("immigration_crowding_violation_pct", 0.0), 4),
        "reward_curve_path": str(reward_curve_path) if reward_curve_path else "",
        "model_path": str(model_path) if model_path else "",
    }
    file_exists = LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def track_run(
    agent,
    config: str,
    env_factory,
    episodes: int,
    eval_seed: int,
    rewards: Optional[list[float]] = None,
    verbose_episode: bool = False,
    extra_metadata: Optional[dict] = None,
) -> dict:
    """One call every train_*.py / eval script makes at the end of a run.
    Evaluates the agent, saves the model + metrics + (if trained) reward
    curve, appends the run_log.csv row, and optionally captures a
    verbose-episode queue-length plot -- identically for every algorithm.
    `algorithm` is always agent.name; never passed separately.

    `extra_metadata` is an optional dict merged into metrics.json for
    agents that need to record something the standard fields don't cover
    (e.g. the DP agents' compressed-state-space caveat) -- generic
    passthrough, not special-cased per algorithm.
    """
    algorithm = agent.name

    eval_env = env_factory()
    [eval_result] = agent.evaluate(eval_env, episodes=1, seed=eval_seed)
    summary = eval_env.sim.summary()
    cumulative_reward = eval_result["total_reward"]

    model_path = run_dir(algorithm, config) / f"model{agent.MODEL_EXTENSION}"
    agent.save(model_path)

    reward_curve_path = save_reward_curve(algorithm, config, rewards) if rewards else None

    save_metrics_json(algorithm, config, {
        "algorithm": algorithm,
        "config": config,
        "episodes": episodes,
        "eval_seed": eval_seed,
        "cumulative_reward": cumulative_reward,
        "summary": summary,
        **(extra_metadata or {}),
    })

    log_run(algorithm, config, episodes, eval_seed, summary, cumulative_reward,
            reward_curve_path, model_path)

    verbose_path = None
    if verbose_episode:
        verbose_env = env_factory()
        times, queues = capture_verbose_episode(verbose_env, agent, seed=eval_seed)
        verbose_path = save_verbose_episode_plot(algorithm, config, times, queues)

    return {
        "summary": summary,
        "cumulative_reward": cumulative_reward,
        "model_path": model_path,
        "reward_curve_path": reward_curve_path,
        "verbose_episode_path": verbose_path,
    }
