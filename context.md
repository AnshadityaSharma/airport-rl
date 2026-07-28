# Project Context: RL-Based Smart Airport Security Queue Management

## 1. What this project is

A single custom SimPy-based airport security simulation that acts as **one reusable RL
environment**. Every algorithm from the course syllabus (Q-Learning, SARSA, DQN, PPO, DDPG,
etc.) gets trained and evaluated against THIS environment instead of the standard
Grid World / Taxi-v2 / Mario / financial-markets environments the syllabus originally pairs
them with. This substitution was explicitly approved by the course instructor — the
requirement is "apply the algorithm to your own environment," not "use the environment named
in the syllabus."

Two variants of the environment are required:
- **Domestic airport sim**: fewer checkpoints, faster average processing time, lower variance.
- **International airport sim**: additional immigration/customs stage, more checkpoints,
  higher variance in processing time, generally heavier load.

The system must let the user (a) pick domestic or international, (b) pick which trained
algorithm to run, and (c) view/compare results — without rewriting simulation code each time.

## 2. Non-negotiable design principle

**Build the environment once, correctly, and make every algorithm a plug-in against it.**
Do not build 19 separate simulations. Do not let algorithm-specific code leak into the
simulation core. The simulation should have zero knowledge of which algorithm is driving it.

## 3. Architecture

```
airport-rl/
├── env/
│   ├── simulation.py        # Core SimPy engine (passenger arrivals, checkpoint resources,
│   │                         # queueing logic). No RL concepts here at all.
│   ├── gym_wrapper.py        # Wraps simulation.py in a Gym-style API:
│   │                         # reset() -> obs, step(action) -> (obs, reward, done, info)
│   ├── configs/
│   │   ├── domestic.yaml     # arrival rate, num checkpoints, processing time distribution
│   │   └── international.yaml
│   └── state_encoders.py     # Discretized encoder (for tabular algos) AND
│                              # continuous vector encoder (for deep RL algos), both wrapping
│                              # the same underlying simulation state
│
├── agents/
│   ├── base_agent.py         # Common interface: select_action(state), update(...),
│   │                         # train(env, episodes), save(), load()
│   ├── q_learning.py
│   ├── sarsa.py
│   ├── dp_value_iteration.py
│   ├── dp_policy_iteration.py
│   ├── monte_carlo.py
│   ├── td_learning.py
│   ├── dqn.py
│   ├── double_dqn.py
│   ├── reinforce.py
│   ├── actor_critic.py       # A2C / A3C
│   ├── ppo.py
│   ├── ddpg.py
│   ├── sac.py
│   ├── bandits.py
│   └── ... (one file per algorithm, added incrementally — see Section 6)
│
├── runner/
│   ├── train.py              # CLI: python train.py --env domestic --agent q_learning
│   ├── evaluate.py           # CLI: python evaluate.py --env international --agent ppo
│   └── compare.py            # Runs multiple saved agents on the same env config and
│                              # produces a comparison table/plot
│
├── dashboard/
│   └── app.py                # Streamlit app: dropdown for domestic/international,
│                              # dropdown for which trained agent to run, live view of
│                              # queue lengths / wait times / reward, comparison view
│
├── results/                  # Saved metrics, logs, trained model weights, plots
├── requirements.txt
└── README.md
```

## 4. Environment design (the part that must be gotten right first)

**State (observation):**
- Queue length per checkpoint lane
- Average current wait time per lane
- Number of currently open lanes (out of max available)
- Time-of-day bucket (arrival rate varies through the day)
- Rolling estimate of incoming arrival rate

Provide TWO encodings of this same underlying state:
- A **discretized/bucketed** version for tabular methods (small enough state space for a
  Q-table — bucket queue lengths and wait times into ~5-10 bins each)
- A **raw continuous vector** version for deep RL methods

**Action space:**
- Open lane `i`
- Close lane `i`
- Redirect next passenger to lane `i`
- No-op

Keep this small and discrete for the tabular algorithms. For continuous-control algorithms
(DDPG, SAC) it's fine to extend to a continuous "redirect probability distribution across
lanes" version — but don't build that until the discrete version is fully working and tested.

**Reward:**
- Negative of average passenger waiting time (primary signal)
- Penalty when any queue exceeds a crowding threshold
- Small bonus per passenger successfully processed (throughput)
- Small penalty for opening a lane needlessly (models staffing cost) — keeps the agent from
  trivially "solving" the problem by opening all lanes always

**Episode structure:**
- One episode = one simulated day (or a fixed number of simulated hours)
- `done=True` at end of simulated period

**Domestic vs International differences (config-driven, not code-driven):**
- Different arrival rate curves
- International has an extra sequential stage (immigration) after security
- Different number of max checkpoints
- Different processing time distributions

## 5. Metrics to log for every run (needed for the comparison deliverable)

- Average passenger waiting time
- Average queue length
- Throughput (passengers processed/hour)
- Resource utilization (% time lanes are busy vs idle)
- Cumulative reward per episode
- Training curve (reward vs episode) for learning algorithms

## 6. Build phases (do these in order, do not skip ahead)

1. **Phase 1 — Core simulation**: `simulation.py` with SimPy, no RL yet. Validate by running
   it with a fixed/naive lane-management policy (e.g., "always keep all lanes open") and
   sanity-checking wait times look realistic.
2. **Phase 2 — Gym wrapper + both configs**: `gym_wrapper.py`, `domestic.yaml`,
   `international.yaml`. Validate `reset()`/`step()` work and both configs produce visibly
   different dynamics.
3. **Phase 3 — Baseline heuristic agent**: a simple rule-based agent (e.g., open a new lane
   if queue > N) as a sanity-check baseline before any learning agent. This also becomes a
   comparison baseline later.
4. **Phase 4 — Tabular agents**: Q-Learning, SARSA, DP (value/policy iteration), Monte Carlo,
   TD — using the discretized state encoder. Get one working end-to-end (train, save,
   evaluate) before adding the next.
5. **Phase 5 — Deep RL agents**: DQN, Double DQN, REINFORCE, Actor-Critic, PPO, DDPG, SAC —
   using the continuous state encoder. Same pattern: one at a time, validated before moving on.
6. **Phase 6 — Bandits, comparison experiments**: multi-armed bandit lane-routing variant,
   TD(0) vs MC comparison, Dyna planning-step comparison — these reuse Phase 4/5 infra.
7. **Phase 7 — Dashboard**: Streamlit app to switch domestic/international, pick an agent,
   run it, and view metrics live. Build this last, once there's something real to show.
8. **Phase 8 — Comparison report**: `compare.py` that loads all trained agents and produces
   the final comparison table/plots (Section 5 metrics) across algorithms and across
   domestic vs international.

## 7. Explicitly out of scope / needs instructor confirmation

- **Mario Bros (syllabus item 18)** does not map onto a queueing simulation — it's a
  pixel-based platformer. Do not attempt to force this into the airport env without
  instructor sign-off. Flag it as a separate decision, not something to silently solve.

## 8. Known constraints from prior work (for consistency with rest of portfolio)

- Prior Streamlit dashboard experience exists (Honeywell hackathon project) — reuse familiar
  patterns for the Phase 7 dashboard rather than learning a new framework.
- No SimPy experience yet — Phase 1 should include enough inline comments/explanation to
  actually learn the library while building, not just produce working code blindly.
