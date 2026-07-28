# Project Progress

This file is a cold-start handoff. If you're picking this project up with no
memory of prior work on it, read this first, then `context.md` for the full
spec. Everything below reflects the state of the repo as of 2026-07-27.

## 1. What this project is

A single custom SimPy-based airport security simulation that acts as **one
reusable RL environment**. Every algorithm from the course syllabus
(Q-Learning, SARSA, DQN, PPO, DDPG, etc.) gets trained and evaluated against
THIS environment instead of the standard Grid World / Taxi-v2 / Mario /
financial-markets environments the syllabus originally pairs them with. This
substitution was explicitly approved by the course instructor — the
requirement is "apply the algorithm to your own environment," not "use the
environment named in the syllabus." Two variants exist: a domestic config
(fewer checkpoints, faster processing, lower variance) and an international
config (more checkpoints, an added immigration/customs stage, higher
variance and load).

## 2. What's done (Phases 1-5's DQN, 7, and 8, complete)

- **Phase 1** — `env/simulation.py`: core SimPy engine (passenger arrivals,
  checkpoint lanes, screening, optional immigration stage). No RL concepts
  in this file at all.
- **Phase 2** — `env/gym_wrapper.py` (`AirportSecurityEnv`, Gymnasium API)
  and `env/state_encoders.py` (three encodings of the same state:
  `discretize_state()` for tabular methods, `continuous_state_vector()` for
  deep RL, `dp_state()` for the DP agents — see Section 5 below).
  `env/configs/domestic.yaml` and `env/configs/international.yaml`.
- **Phase 3** — `agents/heuristic_agent.py`: rule-based lane-management
  baseline (open a lane past a queue threshold, close an idle one), and
  `agents/fixed_policy_agent.py` (the trivial "all lanes open" baseline).
- **Phase 4** — all tabular/DP methods, each trained and evaluated on both
  configs:
  - `agents/q_learning.py` (exp_id 8)
  - `agents/sarsa.py` (exp_id 7)
  - `agents/monte_carlo.py` (exp_id 3)
  - `agents/dp_value_iteration.py` (exp_id 5)
  - `agents/dp_policy_iteration.py` (exp_id 6)
  - `agents/td_learning.py` (exp_id 4 — TD(0) *prediction*, evaluating the
    heuristic's policy, not a control method)

**`results/run_log.csv` is the source of truth for exact numbers** — one row
per run, with `avg_total_wait_min`, `throughput_per_hour`,
`cumulative_reward`, crowding percentages, and paths to that run's saved
model/reward-curve. Don't rely on numbers quoted in chat transcripts or old
summaries; re-derive from this file or from `results/<algorithm>/<config>/
metrics.json`, which carries the same numbers plus any algorithm-specific
notes (e.g. the DP caveat, TD(0)'s validation stats).

**Phase 5's first agent, DQN, is also done** (`agents/dqn.py`, exp_id 9,
`continuous_state_vector()` encoding). Notably: it's the best or
near-best performer on BOTH configs, including beating every tabular
method (and DP) on international (cumulative reward -1109.7, vs fixed's
-1038.9, heuristic's -1744.1, DP's -1792.9, and Q-Learning/SARSA/Monte
Carlo's -9492.0/-11745.0/-5000.6) -- see Section 5 for why this matters.

**Phase 7's dashboard is also done**: `dashboard/app.py` + `dashboard/
agent_registry.py`, a Streamlit app with two tabs. Launch it with
`streamlit run dashboard/app.py` (or via the `dashboard` entry in
`.claude/launch.json` if your tooling supports launching dev servers that
way). `RUN.md` is the beginner-facing walkthrough for it — if you change
the controls or the lane display, update that file too.

- **Playback** — pick a config and one of the 8 trained agents and watch a
  simulated day play out. The headline visual is a per-lane panel: one
  horizontal bar per security lane, colored by crowding severity (the
  Crowded cutoff is the sim's own `crowding_threshold`, i.e. the same line
  the metrics and reward penalize, not a display-only choice), with closed
  lanes dimmed. A closed lane that still has people queued reads
  "Closed · draining" rather than showing empty, because `close_lane` only
  stops *new* arrivals being routed there — anyone already queued still
  gets served. Wait time and cumulative reward stay as line charts (single
  series each, readable); the old 8-series per-lane line chart was replaced
  because overlapping spiky lines were unreadable.
- **Compare** — pick a config and 2-4 agents, run them all on the *same*
  seed, and get a metrics table plus four bar panels (one per metric, since
  reward is in the thousands while crowding is a percentage — a shared axis
  would flatten everything but reward). Each agent keeps one color across
  all four panels. `compare_figure()` is a pure function precisely so it
  can be rendered and eyeballed outside Streamlit.

Verified end-to-end in a real browser: Domestic+Fixed (92.2), International+
Fixed (−1038.9), International+SARSA (−11745.0, and the lane panel correctly
showed 5 lanes red-Crowded, 2 Closed, 1 "Closed · draining" with 55 still
queued), plus Compare on both configs — every displayed metric matched
`results/run_log.csv` exactly.

One environment note: this machine's pandas 3.0.5 install had its compiled
DLLs blocked by a Windows Application Control policy; downgrading to
`pandas==2.2.3` fixed it. If the dashboard fails to import pandas on a
fresh machine, check that first before assuming it's a code bug.

**Phase 8's findings report is also done**: `Phase8_Findings_Report.ipynb`
at the project root — a Jupyter notebook, not a static document. Every
table and figure in it is generated by executing its own cells against
`results/run_log.csv` and `results/<algorithm>/<config>/metrics.json` live,
so re-running it (`jupyter nbconvert --to notebook --execute --inplace
Phase8_Findings_Report.ipynb`) after any future training run regenerates
the report against current data rather than a frozen snapshot. It presents
the full 8-method comparison, then walks through the three findings in
Section 5 below in narrative form (DP's compressed state space, the
tabular degradation ordering, and DQN's closing result) — written as a
findings report, not a table dump. This is the one to hand to the
professor.

## 3. What's next

See `context.md` Section 6 for the authoritative phase breakdown, and
`context.md`'s syllabus exp_id mapping table for which number each algorithm
logs under (don't guess a number that isn't already listed there — add it
to that table first, deliberately, before logging anything).

With Phases 1-4, DQN, 7, and 8 done, what's left is entirely the deferred
work below — there is no other "next" item pending.

### Deferred — add later following the Section 4 pattern

These were deliberately paused, not cancelled or forgotten. Resume them
whenever asked, using the Section 4 checklist exactly as every algorithm so
far has:

- **Rest of Phase 5** (`continuous_state_vector()` encoding): Double DQN,
  REINFORCE, Actor-Critic, PPO, DDPG, SAC.
- **Phase 6 — bandits and comparison experiments**: a multi-armed bandit
  lane-routing variant, a TD(0)-vs-Monte-Carlo comparison, and a Dyna
  planning-step comparison. These reuse Phase 4/5 infrastructure.

## 4. The pattern for adding a new algorithm

Every algorithm so far follows the same recipe. Follow it in order:

1. **Create `agents/<name>.py`** implementing `agents/base_agent.py`'s
   interface (`select_action`, `update`, `train`, `evaluate`, `save`,
   `load`). Give the class a `name` attribute — this is used everywhere
   downstream (results folder name, `run_log.csv` row, exp_id lookup), so
   pick it to match the syllabus mapping key. If the algorithm's training
   loop doesn't fit the base class's default "select action, step, update"
   loop (e.g. it needs the next action before updating, or needs a full
   episode's trajectory before it can update at all), override
   `_run_episode` directly rather than distorting `update()`'s shared
   signature for every other agent — see `agents/sarsa.py` and
   `agents/monte_carlo.py` for two different examples of this.
2. **Pick the right state encoding** from `env/state_encoders.py`:
   `discretize_state()` for tabular methods, `continuous_state_vector()`
   for deep RL (set `obs_type` accordingly when constructing
   `AirportSecurityEnv`). Don't invent a new encoding unless the algorithm
   genuinely can't work with either existing one — that happened exactly
   once so far (DP; see Section 5) and required an explicit discussion
   before writing code, not a unilateral decision.
3. **Train and evaluate on both `domestic` and `international` configs**,
   using the same episode budget, seeds, and hyperparameter-schedule shape
   as the existing tabular methods where the algorithm allows it (3000
   training episodes, `TRAIN_SEED`/`EVAL_SEED` from `train_q_learning.py`,
   epsilon schedule 1.0 → 0.05 with 0.999 decay) so results stay comparable.
   Look at `train_q_learning.py`, `train_sarsa.py`, or `train_dqn.py` as
   templates depending on which fits the new algorithm's shape.
4. **Use the shared tracking** in `runner/experiment_tracking.py` —
   call `track_run(agent, config, env_factory, episodes, eval_seed, ...)`
   at the end of training. This writes `results/<algorithm>/<config>/`
   (model, metrics.json, reward_curve.png if applicable) and appends one
   row to `results/run_log.csv`, keyed off `agent.name`. Never write to a
   real config name (`"domestic"`, `"international"`) during a smoke test —
   use a scratch config label instead (e.g. `"_smoketest"`) so a small
   test run can't silently overwrite real tracked results. This is not a
   hypothetical warning: it happened once during this project (see
   Section 6) and cost real recovery time.
5. **Include heartbeat logging from the start** — call
   `runner.experiment_tracking.train_with_heartbeat(agent, env, episodes,
   seed, label)` instead of `agent.train(episodes=N, seed=...)` directly if
   the algorithm fits the base class's default loop (most do), or call
   `log_heartbeat(label, i, total, t0)` manually inside a custom loop
   (DP's `collect_transitions` and TD(0)'s `collect_td_and_mc` do this).
   Without it, a slow or stalled long-running background job is
   indistinguishable from a hang without external CPU/filesystem polling —
   this also happened once (Section 6) and took real effort to diagnose.
6. **Add the algorithm's exp_id to the syllabus mapping** (in `context.md`,
   mirrored in `runner/experiment_tracking.py::SYLLABUS_EXP_ID`) *before*
   logging anything for it. If the number isn't already confirmed there,
   stop and ask rather than assigning one — this number has to line up
   with what's being graded.

## 5. Key findings so far (don't relitigate these)

- **DP operates on a genuinely different, smaller state space than every
  other tabular method**, and this is not a minor footnote. Value/Policy
  Iteration need an explicit transition model `P(s'|s,a)`, which the
  simulator only supports via sampling, not lookup — so `env/
  state_encoders.py::dp_state()` compresses state down to (total queue
  bucket, open-lane count, time-of-day bucket), dropping all per-lane
  detail, and `agents/dp_model.py` builds a certainty-equivalence model
  from sampled rollouts covering only empirically-reachable states, not
  full coverage. This is why DP's numbers land close to (sometimes better
  than) the fixed/heuristic baselines on international while Q-Learning/
  SARSA collapse there — DP is solving an easier, compressed version of
  the same problem. Every DP result must carry this caveat
  (`agents/dp_model.py::DP_STATE_CAVEAT`) wherever it's compared against
  the other tabular methods — never present it as apples-to-apples without
  that caveat attached.
- **On the international config specifically, the fine-grained tabular
  methods degrade in this order, worst to least-bad: SARSA > Q-Learning >
  TD(0) > Monte Carlo** (Monte Carlo degrades noticeably less severely than
  the other three). The root cause is the same across all of them: the
  discretized per-lane state space is far larger than what 3000 training
  episodes can adequately sample on international (on the order of 190k-
  250k distinct states visited, most only a handful of times), so bootstrapped
  online methods (SARSA, Q-Learning, TD(0)) compound estimation error faster
  than Monte Carlo's unbiased-but-higher-variance full returns do. This
  pattern held up across a follow-up experiment (extending Q-Learning's
  training from 3000 to 8000 episodes only partially closed the gap, with
  high remaining variance across evaluation seeds) — treat "more episodes"
  as a partial mitigation, not a fix, for this class of method on
  international's state space.
- **DQN's function approximation resolves the sparsity problem outright,
  and beats DP's compressed-state shortcut too.** DQN uses the full
  per-lane `continuous_state_vector()` (no compression, unlike DP, and no
  per-state table, unlike the other tabular methods), and on
  international it reached cumulative reward -1109.7 — dramatically
  better than Q-Learning/SARSA/Monte Carlo (-9492.0/-11745.0/-5000.6) and
  even better than DP's compressed-state result (-1792.9), landing very
  close to the fixed all-open baseline (-1038.9). Its training curves
  (`results/dqn/<config>/reward_curve.png`) converge fast and stay stable
  on both configs — a sharp contrast to the tabular methods' noisy,
  still-climbing international curves. This is the expected story for why
  Phase 5 exists: a network generalizes across similar states instead of
  needing each one individually visited, so it doesn't have to trade away
  state resolution the way DP did to make sampling tractable.

## 6. Known one-off incident (resolved, not ongoing)

While smoke-testing a code change, a validation run was accidentally invoked
using the real `"domestic"` config label instead of a scratch one, which
overwrote 5 real tracked results (Q-Learning, SARSA, Monte Carlo, Value
Iteration, Policy Iteration — all on domestic) with garbage from a 25-episode
test run. This was caught, and all 5 were retrained at the correct episode
count and verified to reproduce the original historical values exactly
(same reward, same summary metrics, to 4 decimal places) — international's
results were confirmed untouched throughout (via file-modification
timestamps predating the incident, plus a functional re-evaluation
reproducing historical numbers exactly). `results/run_log.csv` reflects the
restored, correct state. This is recorded here purely so it isn't
rediscovered and re-investigated later as if it were a live issue — it
isn't. It's also *why* Section 4 above insists on scratch config labels for
smoke tests going forward.
