"""Phase 7: Streamlit dashboard, two modes.

**Playback** — pick a config and one trained agent, watch its policy run
through one simulated day: a per-lane queue panel (one bar per lane,
colored by crowding severity) updating each decision step, plus wait
time and cumulative reward over time.

**Compare** — pick a config and 2-4 agents, run them all on the *same*
seed (i.e. the identical simulated day) and put their key metrics side
by side. This is the mode that shows the project's central finding
directly: on the international config some agents hold steady while
others collapse.

Both modes build on the same loop the --verbose-episode flag uses
(runner/experiment_tracking.py::capture_verbose_episode): reset, then
select_action/step, reading info["raw_state"] each step. That helper
returns a whole trace at once so it can't be reused directly for live
streaming, but the mechanics are identical.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from agent_registry import AGENT_REGISTRY, RESULTS_DIR, load_agent

CONFIGS = {
    "Domestic": "env/configs/domestic.yaml",
    "International": "env/configs/international.yaml",
}

# Status colors. These are Okabe-Ito hues rather than literal green/yellow/
# red: they still read as green/amber/red to full-color vision, but stay
# distinguishable under common color-vision deficiency, where a naive
# green-vs-red pair does not. Every bar also carries its queue count and a
# status word, so severity is never communicated by color alone.
STATUS_COLORS = {
    "Clear": "#009E73",
    "Busy": "#E69F00",
    "Crowded": "#D55E00",
    "Closed": "#8C9196",
}
# Fixed assignment order for compare mode, so an agent keeps the same
# color across all four metric panels (color follows the entity, not its
# rank within any one panel).
COMPARE_COLORS = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]

st.set_page_config(page_title="Airport Security RL Dashboard", layout="wide")
st.title("Airport Security Queue Management")


def lane_status(queue: int, threshold: float, is_open: bool) -> str:
    """Severity label for one lane. The Crowded cutoff is the simulation's
    own crowding threshold -- the same line that counts as a violation in
    the metrics and gets penalized in the reward -- rather than an
    arbitrary display choice.
    """
    if not is_open:
        return "Closed"
    if queue > threshold:
        return "Crowded"
    if queue > threshold / 2:
        return "Busy"
    return "Clear"


def render_lane_panel(queue_lengths, lane_open_flags, threshold: float, scale_max: float) -> str:
    rows = []
    for lane_id, (queue, is_open) in enumerate(zip(queue_lengths, lane_open_flags)):
        status = lane_status(queue, threshold, is_open)
        color = STATUS_COLORS[status]
        pct = min(100.0, (queue / scale_max) * 100.0) if scale_max > 0 else 0.0
        # A closed lane keeps serving whoever was already queued -- only new
        # arrivals stop being routed to it -- so say "draining" rather than
        # implying the queue vanished the moment it closed.
        note = "Closed &middot; draining" if (not is_open and queue > 0) else status
        row_opacity = "0.55" if not is_open else "1"
        rows.append(
            f'<div style="display:flex;align-items:center;gap:10px;margin:5px 0;opacity:{row_opacity};">'
            f'  <div style="width:62px;font-size:0.85rem;opacity:0.75;">Lane {lane_id}</div>'
            f'  <div style="flex:1;height:22px;background:rgba(128,128,128,0.20);border-radius:4px;overflow:hidden;">'
            f'    <div style="width:{pct:.1f}%;height:100%;background:{color};border-radius:4px;"></div>'
            f'  </div>'
            f'  <div style="width:42px;text-align:right;font-variant-numeric:tabular-nums;font-weight:600;">{queue}</div>'
            f'  <div style="width:132px;font-size:0.82rem;">'
            f'    <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{color};margin-right:6px;"></span>'
            f'    {note}</div>'
            f'</div>'
        )
    return "".join(rows)


def status_legend(threshold: float) -> str:
    items = [
        ("Clear", f"queue &le; {threshold / 2:g}"),
        ("Busy", f"{threshold / 2:g} &ndash; {threshold:g}"),
        ("Crowded", f"&gt; {threshold:g} (counts as a violation)"),
        ("Closed", "not taking new arrivals"),
    ]
    chips = "".join(
        f'<span style="margin-right:16px;white-space:nowrap;">'
        f'<span style="display:inline-block;width:9px;height:9px;border-radius:50%;'
        f'background:{STATUS_COLORS[label]};margin-right:5px;"></span>'
        f'<b>{label}</b> <span style="opacity:0.7;">{desc}</span></span>'
        for label, desc in items
    )
    return f'<div style="font-size:0.8rem;margin-bottom:6px;">{chips}</div>'


COMPARE_METRICS = ["Avg wait (min)", "Throughput (pax/hr)", "Security crowding %", "Cumulative reward"]
LOWER_IS_BETTER = {"Avg wait (min)", "Security crowding %"}


def compare_figure(results: dict, agent_labels: list):
    """One panel per metric rather than one grouped chart: reward is in the
    thousands while crowding is a percentage, so a shared axis would flatten
    every metric except reward into invisible slivers. Each agent keeps the
    same color across all four panels, so color identifies the agent rather
    than its rank within any one panel.
    """
    color_for = {label: COMPARE_COLORS[i % len(COMPARE_COLORS)] for i, label in enumerate(agent_labels)}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, metric in zip(axes, COMPARE_METRICS):
        values = [results[label][metric] for label in agent_labels]
        colors = [color_for[label] for label in agent_labels]
        bars = ax.bar(range(len(agent_labels)), values, color=colors)
        direction = "lower is better" if metric in LOWER_IS_BETTER else "higher is better"
        ax.set_title(f"{metric}\n({direction})", fontsize=10)
        ax.set_xticks(range(len(agent_labels)))
        ax.set_xticklabels(agent_labels, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.axhline(0, color="#888888", linewidth=0.8)
        # Headroom so the value label above a bar isn't clipped by the axes.
        top = max(values + [0]) * 1.18 or 1
        bottom = min(values + [0]) * 1.18
        ax.set_ylim(bottom, top)
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:g}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points",
                xytext=(0, 4 if value >= 0 else -12),
                ha="center",
                fontsize=8,
            )
    fig.tight_layout()
    return fig


def load_td_vs_mc_samples(config_name: str):
    """Loads the precomputed per-state TD(0)-vs-MC sample for one config
    (dashboard/precompute_td_vs_mc_samples.py), or None if it hasn't been
    generated yet. Not computed live in the dashboard: the full comparison
    train_td_learning.py runs takes ~25-70 minutes per config, so this
    reads a small precomputed CSV instead.
    """
    path = RESULTS_DIR / "td_learning" / config_name / "td_vs_mc_samples.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def td_vs_mc_figure(samples_by_config: dict):
    """One scatter panel per config: TD(0)'s learned V(s) against the
    first-visit Monte Carlo return estimate for the same sampled states,
    both evaluating the SAME fixed (heuristic) policy. Points on the
    diagonal are states where the two estimates agree; scatter away from
    it is TD(0)'s bootstrapping error relative to MC's unbiased-but-higher-
    variance return estimate.
    """
    n = len(samples_by_config)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, (config_name, df) in zip(axes, samples_by_config.items()):
        ax.scatter(df["mc_value"], df["td_value"], s=14, alpha=0.6, color="#0072B2")
        lo = min(df["mc_value"].min(), df["td_value"].min())
        hi = max(df["mc_value"].max(), df["td_value"].max())
        ax.plot([lo, hi], [lo, hi], color="#888888", linestyle="--", linewidth=1, label="TD = MC (perfect agreement)")
        ax.set_title(f"{config_name.capitalize()} ({len(df)} sampled states)", fontsize=11)
        ax.set_xlabel("First-visit MC return estimate")
        ax.set_ylabel("TD(0) predicted value")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def run_episode_headless(agent_label: str, config_name: str, config_path: str, seed: int):
    """Run one full episode with no playback delay or live rendering, and
    return its end-of-day summary plus cumulative reward.
    """
    agent, env = load_agent(agent_label, config_name, config_path)
    state, info = env.reset(seed=int(seed))
    agent.on_episode_start(info)
    done = False
    cumulative_reward = 0.0
    while not done:
        action = agent.select_action(state, info)
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        cumulative_reward += reward
    return env.sim.summary(), cumulative_reward


playback_tab, compare_tab, td_tab = st.tabs([
    "▶  Playback (one agent)", "⚖  Compare agents", "📈  Exp 4: Grid World - TD",
])


# --------------------------------------------------------------------------
# Playback mode
# --------------------------------------------------------------------------
with playback_tab:
    st.caption(
        "Runs one trained agent's policy through a single simulated day, and streams "
        "the queue at every security lane as it happens."
    )

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        config_label = st.selectbox("Config", list(CONFIGS.keys()), key="pb_config")
    with col2:
        agent_label = st.selectbox("Agent", list(AGENT_REGISTRY.keys()), key="pb_agent")
    with col3:
        seed = st.number_input("Eval seed", value=42, step=1, key="pb_seed",
                                help="Same seed = the exact same simulated day, so two agents "
                                     "are compared on identical passenger arrivals.")

    speed = st.slider("Playback speed (seconds per decision step)", 0.0, 0.2, 0.02, 0.01, key="pb_speed")
    run_clicked = st.button("Run simulation", type="primary", key="pb_run")

    config_name = config_label.lower()
    config_path = CONFIGS[config_label]

    if run_clicked:
        try:
            agent, env = load_agent(agent_label, config_name, config_path)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()

        state, info = env.reset(seed=int(seed))
        agent.on_episode_start(info)
        max_lanes = env.max_lanes
        threshold = env.sim.crowding_threshold

        st.subheader("Security lanes — queue right now")
        st.markdown(status_legend(threshold), unsafe_allow_html=True)
        lane_placeholder = st.empty()
        scale_caption = st.empty()

        metric_cols = st.columns(4)
        reward_metric = metric_cols[0].empty()
        wait_metric = metric_cols[1].empty()
        step_metric = metric_cols[2].empty()
        lanes_metric = metric_cols[3].empty()

        chart_cols = st.columns(2)
        chart_cols[0].markdown("**Average wait time (minutes)**")
        wait_placeholder = chart_cols[0].empty()
        chart_cols[1].markdown("**Cumulative reward**")
        reward_placeholder = chart_cols[1].empty()

        done = False
        cumulative_reward = 0.0
        step = 0
        total_steps = int(env.sim.sim_duration // env.step_duration_min)
        time_history: list = []
        wait_history: list = []
        reward_history: list = []
        # Bar scale grows to fit the worst queue seen so far, but never
        # shrinks -- a scale that rebased downward mid-run would make a
        # queue look like it grew when it actually shrank.
        scale_max = max(threshold * 2, 1)

        while not done:
            action = agent.select_action(state, info)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            cumulative_reward += reward
            step += 1

            raw = info["raw_state"]
            queue_lengths = raw["queue_lengths"]
            # raw_state reports how many lanes are open, not which ones, so
            # read the per-lane flags off the sim directly for display.
            lane_open_flags = [lane.is_open for lane in env.sim.lanes]
            t = raw["time_now"]
            avg_wait = float(np.mean(raw["avg_waits"])) if raw["avg_waits"] else 0.0

            scale_max = max(scale_max, max(queue_lengths) if queue_lengths else 0)
            time_history.append(t)
            wait_history.append(avg_wait)
            reward_history.append(cumulative_reward)

            lane_placeholder.markdown(
                render_lane_panel(queue_lengths, lane_open_flags, threshold, scale_max),
                unsafe_allow_html=True,
            )
            scale_caption.caption(
                f"Bar length is relative to the longest queue seen so far this run "
                f"({int(scale_max)} passengers). Numbers are exact."
            )

            wait_placeholder.line_chart(pd.DataFrame({"avg wait (min)": wait_history}, index=time_history))
            reward_placeholder.line_chart(pd.DataFrame({"cumulative reward": reward_history}, index=time_history))

            reward_metric.metric("Cumulative reward", f"{cumulative_reward:.1f}")
            wait_metric.metric("Current avg wait (min)", f"{avg_wait:.2f}")
            step_metric.metric("Step", f"{step}/{total_steps}")
            lanes_metric.metric("Open lanes", f"{raw['num_open_lanes']}/{max_lanes}")

            if speed > 0:
                time.sleep(speed)

        summary = env.sim.summary()
        st.success("Simulation complete — one full simulated day.")
        final_cols = st.columns(5)
        final_cols[0].metric("Final cumulative reward", f"{cumulative_reward:.1f}")
        final_cols[1].metric("Avg total wait (min)", f"{summary['avg_wait_time_min']:.2f}")
        final_cols[2].metric("Throughput (pax/hr)", f"{summary['throughput_per_hour']:.1f}")
        final_cols[3].metric("Security crowding %", f"{summary['crowding_violation_pct']:.1f}")
        if "immigration_crowding_violation_pct" in summary:
            final_cols[4].metric("Immigration crowding %", f"{summary['immigration_crowding_violation_pct']:.1f}")
    else:
        st.info("Pick a config and agent, then click **Run simulation**.")


# --------------------------------------------------------------------------
# Compare mode
# --------------------------------------------------------------------------
with compare_tab:
    st.caption(
        "Runs 2-4 agents through the **same** simulated day and puts their results "
        "side by side. Try International with Exp 7 (SARSA) and Exp 9 (DQN) together."
    )

    ccol1, ccol2 = st.columns([1, 1])
    with ccol1:
        cmp_config_label = st.selectbox("Config", list(CONFIGS.keys()), key="cmp_config")
        cmp_seed = st.number_input("Eval seed (shared by every agent)", value=42, step=1, key="cmp_seed",
                                    help="Every agent runs against the identical simulated day, so "
                                         "differences in the results come from the policy, not luck.")
    with ccol2:
        cmp_agents = st.multiselect(
            "Agents to compare (pick 2-4)",
            list(AGENT_REGISTRY.keys()),
            default=["Exp 7: TD SARSA - Taxi-v2", "Exp 9: DQN - implementation - financial markets"],
            key="cmp_agents",
        )

    cmp_run = st.button("Run comparison", type="primary", key="cmp_run")

    cmp_config_name = cmp_config_label.lower()
    cmp_config_path = CONFIGS[cmp_config_label]

    if cmp_run:
        if len(cmp_agents) < 2:
            st.warning("Pick at least 2 agents to compare.")
            st.stop()
        if len(cmp_agents) > 4:
            st.warning("Pick at most 4 agents — more than that gets hard to read.")
            st.stop()

        results = {}
        progress = st.progress(0.0, text="Running agents…")
        for idx, label in enumerate(cmp_agents):
            progress.progress(idx / len(cmp_agents), text=f"Running {label}…")
            try:
                summary, cumulative_reward = run_episode_headless(
                    label, cmp_config_name, cmp_config_path, int(cmp_seed)
                )
            except FileNotFoundError as e:
                st.error(str(e))
                st.stop()
            results[label] = {
                "Avg wait (min)": round(summary["avg_wait_time_min"], 2),
                "Throughput (pax/hr)": round(summary["throughput_per_hour"], 1),
                "Security crowding %": round(summary["crowding_violation_pct"], 1),
                "Cumulative reward": round(cumulative_reward, 1),
            }
        progress.progress(1.0, text="Done")
        progress.empty()

        table = pd.DataFrame(results).T
        table.index.name = "Agent"

        st.subheader(f"{cmp_config_label} — same day (seed {int(cmp_seed)}), {len(cmp_agents)} agents")
        st.dataframe(table, use_container_width=True)

        fig = compare_figure(results, cmp_agents)
        st.pyplot(fig)
        plt.close(fig)

        best = max(results, key=lambda label: results[label]["Cumulative reward"])
        worst = min(results, key=lambda label: results[label]["Cumulative reward"])
        if best != worst:
            st.info(
                f"On this day, **{best}** scored highest (reward "
                f"{results[best]['Cumulative reward']:.1f}, avg wait "
                f"{results[best]['Avg wait (min)']:.2f} min) and **{worst}** scored lowest "
                f"(reward {results[worst]['Cumulative reward']:.1f}, avg wait "
                f"{results[worst]['Avg wait (min)']:.2f} min). Both faced the identical "
                f"passenger arrivals — the difference is entirely the policy."
            )
    else:
        st.info("Pick a config and 2-4 agents, then click **Run comparison**.")


# --------------------------------------------------------------------------
# Exp 4: Grid World - TD(0) prediction (not a control method)
# --------------------------------------------------------------------------
with td_tab:
    st.caption(
        "TD(0) is a **prediction** method — it estimates how good a fixed policy is, "
        "state by state — not a **control** method that chooses actions, so it has no "
        "lanes to open or close and can't run through the playback view above."
    )

    samples_by_config = {
        config_name: df
        for config_name in CONFIGS
        if (df := load_td_vs_mc_samples(config_name.lower())) is not None
    }

    if not samples_by_config:
        st.warning(
            "No precomputed TD(0)-vs-MC sample found. Generate it with:\n\n"
            "`python dashboard/precompute_td_vs_mc_samples.py`"
        )
    else:
        st.subheader("TD(0) predicted value vs. Monte Carlo return, per sampled state")
        fig = td_vs_mc_figure(samples_by_config)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Both estimates evaluate the same heuristic policy on the same trajectories: "
            "TD(0) bootstraps a value per state one step at a time, Monte Carlo averages "
            "actual returns from that state to the end of the day. Agreement (points near "
            "the dashed diagonal) is evidence TD(0)'s bootstrapped estimate is tracking the "
            "policy's true value, not evidence about which policy is best."
        )
