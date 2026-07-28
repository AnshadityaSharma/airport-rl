"""Phase 4 follow-up: does international Q-Learning improve with more
training, or has it already flattened at a bad plateau by 3000 episodes?
Extends training to 8000 episodes -- same seed, same hyperparameters, same
discretization bins -- and checks reward-per-episode across the run rather
than just the final number.

Numpy's Generator produces a deterministic, prefix-stable stream, so
requesting 8000 sub-seeds from the same TRAIN_SEED reproduces the exact
same first 3000 simulated days (and thus the same Q-table trajectory) as
the original 3000-episode run before continuing further -- this is
equivalent to resuming from that checkpoint, just simpler to write.
"""

import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.gym_wrapper import AirportSecurityEnv
from agents.q_learning import QLearningAgent
from compare_configs import run_fixed_policy
from run_heuristic_baseline import run_heuristic
from train_q_learning import moving_average, TRAIN_SEED, EVAL_SEED
from runner.experiment_tracking import train_with_heartbeat

CONFIG_PATH = "env/configs/international.yaml"
TRAIN_EPISODES = 8000
PREVIOUS_EPISODES = 3000

if __name__ == "__main__":
    env = AirportSecurityEnv(CONFIG_PATH, obs_type="discrete")
    agent = QLearningAgent(
        max_lanes=env.max_lanes,
        n_actions=env.action_space.n,
        alpha=0.1,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.999,
        seed=0,
    )

    print(f"training international Q-Learning for {TRAIN_EPISODES} episodes "
          f"(extends the original {PREVIOUS_EPISODES}-episode run)...")
    t0 = time.time()
    episode_results = train_with_heartbeat(agent, env, TRAIN_EPISODES, TRAIN_SEED, label="international_extended q_learning")
    elapsed = time.time() - t0
    rewards = [r["total_reward"] for r in episode_results]
    print(f"done in {elapsed:.1f}s. Unique states visited: {len(agent.q_table)}. "
          f"Final epsilon: {agent.epsilon:.4f}")

    for label, sl in [
        ("episodes 1-100", slice(0, 100)),
        ("episodes 1400-1500", slice(1400, 1500)),
        ("episodes 2900-3000 (end of original run)", slice(2900, 3000)),
        ("episodes 4900-5000", slice(4900, 5000)),
        ("episodes 6900-7000", slice(6900, 7000)),
        ("episodes 7900-8000 (final)", slice(7900, 8000)),
    ]:
        print(f"  {label}: avg reward = {np.mean(rewards[sl]):.1f}")

    save_path = "results/q_learning/international_extended/model.pkl"
    agent.save(save_path)
    print(f"saved extended agent to {save_path} (original 3000-ep agent left untouched)")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rewards, alpha=0.25, color="tab:orange", label="episode reward")
    smoothed = moving_average(rewards, window=50)
    offset = len(rewards) - len(smoothed)
    ax.plot(range(offset, len(rewards)), smoothed, color="tab:orange", linewidth=2, label="50-episode moving avg")
    ax.axvline(PREVIOUS_EPISODES, color="gray", linestyle="--",
               label=f"original run stopped here ({PREVIOUS_EPISODES} episodes)")
    ax.set_title("Q-Learning training reward -- international, extended to 8000 episodes")
    ax.set_xlabel("episode")
    ax.set_ylabel("cumulative reward")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = "results/plots/q_learning_international_extended.png"
    fig.savefig(out_path, dpi=120)
    print(f"saved plot to {out_path}")

    eval_env = AirportSecurityEnv(CONFIG_PATH, obs_type="discrete")
    print("\nEvaluation across seeds (8000-episode agent):")
    for seed in [1, 2, 3, 42, 99]:
        [r] = agent.evaluate(eval_env, episodes=1, seed=seed)
        s = eval_env.sim.summary()
        print(f"  seed={seed}: reward={r['total_reward']:.1f}  avg_wait={s['avg_wait_time_min']:.1f}  "
              f"crowding%={s['crowding_violation_pct']:.1f}  still_stuck={s['passengers_still_in_system']}")

    fixed_summary, fixed_reward, _ = run_fixed_policy(CONFIG_PATH, seed=EVAL_SEED)
    heur_summary, heur_reward, _, _ = run_heuristic(CONFIG_PATH, seed=EVAL_SEED)
    [eval_result] = agent.evaluate(eval_env, episodes=1, seed=EVAL_SEED)
    print(f"\nAt EVAL_SEED={EVAL_SEED}: fixed={fixed_reward:.1f}  heuristic={heur_reward:.1f}  "
          f"Q-Learning(8000ep)={eval_result['total_reward']:.1f}  "
          f"(Q-Learning(3000ep) was -16898.2)")
