# Project Progress

This file is a cold-start handoff. If you're picking this project up with no
memory of prior work on it, read this first, then `context.md` for the full
spec. Sections 1-2 and 4-6 reflect the repo's state as of 2026-07-27; Section
2a (and Section 5's final-standings entry) reflect further work through
2026-07-30, by which point every algorithm on the syllabus was trained.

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

## 2a. Rest of Phase 5 + Phase 6 (started 2026-07-29, complete 2026-07-30)

Every remaining Phase 5 deep-RL agent and all of Phase 6 is now done — Double
DQN, REINFORCE, Actor-Critic, PPO, DDPG, SAC, bandits, TD(0)-vs-MC comparison,
Dyna planning-step comparison. Built one at a time following the Section 4
pattern below, training both configs in the background while the next agent's
code was written. `results/run_log.csv` is still the source of truth for exact
numbers.

**Done:**
- **REINFORCE** (`agents/reinforce.py`, exp_id 11): Monte-Carlo policy
  gradient, categorical policy over `continuous_state_vector()`, standardized-
  return baseline. Matches Fixed almost exactly on both configs (domestic
  92.2, international -1038.9) — effectively rediscovers the "keep every lane
  open" optimum on its own via policy gradient rather than a value table.
- **PPO** (`agents/ppo.py`, exp_id 13): clipped surrogate objective, GAE(λ),
  8-episode rollout batches (see the fixed mid-flight issue below for why).
  Domestic reward 78.9 (0% crowding) — a real, sensible policy, though short
  of Fixed's 92.2. International reward -614.2 beats DQN (-1109.7), Fixed
  (-1038.9), and every tabular/DP method by a wide margin — avg wait down to
  7.0 min (vs Fixed's 11.0), 0% security crowding, immigration crowding cut
  from Fixed's 18.4% to 12.4%. (Superseded as best-on-international by DDPG,
  below — update Section 5's DQN-is-best finding once SAC has also finished.)
- **DDPG** (`agents/ddpg.py`, exp_id 14, non-canonical discrete-action
  adaptation — see the design-fork note below, this caveat applies to every
  number here): domestic reward 80.8 (0% crowding). **International reward
  -467.5 is the best result of any algorithm trained so far on this config**,
  ahead of PPO (-614.2), Fixed (-1038.9), and DQN (-1109.7) — avg wait down to
  5.9 min (vs Fixed's 11.0), 0% security crowding, immigration crowding cut to
  12.2%. Lane utilization checked non-degenerate: all 8 security and all 7
  immigration lanes in active, graduated use (0.42-0.86 range). Notable given
  the adaptation is a genuine compromise (Gumbel-Softmax relaxation + epsilon-
  greedy exploration standing in for DDPG's usual continuous action + noise) —
  the workaround clearly still let the critic learn a useful Q-function here.
- **SAC** (`agents/sac.py`, exp_id 19, discrete-action formulation — a
  legitimate first-class SAC variant, no compromise unlike DDPG above): domestic
  91.5, international -954.6 — both beat Fixed (92.2 is close but SAC is
  slightly under it domestically; -954.6 beats Fixed's -1038.9 internationally).
  **Retrained once after a real bug was caught and fixed** — see "SAC alpha
  runaway" below; this is the corrected, verified result.
- **Bandits** (`agents/bandits.py`, exp_id 15): epsilon-greedy, UCB1, Gaussian
  Thompson Sampling, all redirect-only with lanes held open (see the design-fork
  note below). All three land close to Fixed on both configs — expected, since
  holding every lane open plus reasonable redirecting is already close to this
  environment's optimum. International cumulative reward: epsilon-greedy -842.7
  and Thompson Sampling -941.1 both *beat* Fixed's -1038.9; UCB1 -1148.4 is
  slightly worse. Domestic: all three ~92 (epsilon-greedy 92.3, UCB1 92.0,
  Thompson 92.6), matching Fixed's 92.2.
- **Double DQN** (`agents/double_dqn.py`, exp_id 10): subclasses DQNAgent,
  overriding only the TD target (online network picks the action, target
  network evaluates it — the standard overestimation-bias fix). Domestic
  92.1, essentially matching DQN's 93.9. **International is a documented
  anomaly, investigated and accepted rather than re-run** — see "Double DQN's
  international result" below for the full writeup; short version: the
  training curve is smooth and stable (converges by ~episode 500, matches
  DQN's curve shape and training-time reward), but the final greedy policy
  scores consistently worse than DQN's across every tested seed (mean -1921.8
  vs -1058.2). Also written up as Finding 4 in `Phase8_Findings_Report.ipynb`.
- **Actor-Critic** (`agents/actor_critic.py`, exp_id 12): one-step online A2C,
  shared trunk + policy/value heads, entropy bonus. Domestic 91.5 (matching
  Fixed's 92.2 closely). International -1268.7 — moderately worse than
  Fixed's -1038.9 (about 22%), consistent with A2C's single-sample online
  updates being higher-variance than DQN-family methods' replay-buffered ones;
  lane utilization checked non-degenerate (7 of 8 security lanes actively
  used, one at 0%) — not treated as an anomaly.

**Double DQN's international result — investigated, not re-run (2026-07-29):**
Flagged initially because Double DQN scored dramatically worse than DQN
(-2972.1 vs -1109.7) despite being a near-identical algorithm expected to be
at least as good. Two checks ruled out a bug: (1) lane utilization is not
degenerate — all 8 security lanes and all 7 immigration lanes in active,
graduated use (0.37-0.82 range), unlike the real PPO collapse below, which
used only 2 of 5 lanes; (2) the training reward curve
(`results/plots/double_dqn_reward_curves.png`) is smooth and stable, converging
by episode ~500 and holding a steady plateau for the remaining 2500 episodes,
closely matching DQN's own curve shape and training-time reward level. A
seed-42-specific fluke was also ruled out: re-evaluating both already-trained
models across 5 held-out seeds (42, 7, 99, 123, 2026 — no retraining) showed
Double DQN consistently worse (mean -1921.8) than DQN (mean -1058.2) on every
seed, though with some best/worst overlap (Double DQN's best seed beats DQN's
worst). **Conclusion: a genuine training outcome, not a bug or an unlucky eval
seed.** Bias correction is a variance/robustness tool, not a guaranteed
improvement — on this run, with this training seed, Double DQN's correction
converged to a policy that generalizes worse than plain DQN's overestimating
one, despite reaching similar training-time reward. Recorded as-is rather than
re-run with a different seed to chase a better number.

- **Dyna-Q planning-step sweep** (`agents/dyna_q.py`, exp_id 17): planning_steps
  in {0, 5, 20, 50}, both configs, all complete. Built-in sanity check passed
  exactly: n=0 reduces to plain Q-Learning's update rule with no planning, and
  its results match Q-Learning's own tracked numbers exactly on both configs
  (domestic 75.9, **international -9492.0 to the decimal** — confirms the
  implementation is correct, not just plausible). More planning generally
  recovers toward the Fixed baseline versus n=0's collapse, but **not
  monotonically**: domestic reward is 75.9 (n=0) -> 11.1 (n=5, a dip) -> 90.5
  (n=20) -> 91.4 (n=50); international is -9492.0 (n=0) -> **-831.9 (n=5, actually
  *beats* Fixed's -1038.9)** -> -2208.2 (n=20) -> -1362.7 (n=50). The
  international non-monotonicity is a real, plausible Dyna-Q effect, not
  noise to explain away: with ~200k+ states visited (see `Model size` in
  `results/dyna/international_planning<N>/`), the tabular sample model is
  built from very sparse per-state data, so heavier planning (n=20, 50)
  replays a less reliable model more often, amplifying its errors faster than
  it amplifies genuine learning — moderate planning (n=5) gets the benefit
  without over-trusting a shaky model. Canonical dashboard entry ("Exp 17:
  Dyna-Q (planning_steps=20)") uses the n=20 run, re-tracked under the plain
  config label via `track_run` (not retrained) so it fits the same
  single-model-per-config dashboard pattern as every other agent; the full
  sweep lives under `results/dyna/<config>_planning<N>/`.

**Design forks resolved with the user during this work (see inline module
docstrings for the full writeup):**
- DDPG/SAC action space: environment stays purely discrete for both. SAC uses
  the legitimate SAC-Discrete formulation (`agents/sac.py`); DDPG uses a
  documented non-canonical Gumbel-Softmax adaptation over the discrete actions
  (`agents/ddpg.py`) — not textbook continuous-control DDPG, flagged
  everywhere its numbers appear (dashboard label, metrics.json, this file).
- Bandit lane-routing variant: bandit-restricted full environment (agent only
  ever emits redirect actions, all lanes held open) rather than a standalone
  stationary bandit harness — non-stationary-reward caveat documented in
  `agents/bandits.py`.

**One fixed mid-flight issue:** PPO's first implementation used a single
144-step episode as its entire rollout batch, which collapsed on domestic
(reward degraded from -227.6 to -8422.3 over training; final policy used only
2 of 5 lanes, scored -4459 vs Fixed's +92.2). Root cause: too small/noisy a
batch for PPO's per-update variance given this environment's large reward
swings. Fixed by accumulating `rollout_episodes=8` episodes per update instead
of one, plus gradient clipping (`agents/ppo.py` module docstring has the full
writeup) — confirmed via a 300-episode smoke test showing a clean upward
trend before the full retrain. Re-verify this reasoning if PPO's numbers ever
look similarly degenerate again.

**Another fixed mid-flight issue — SAC's international run (2026-07-29/30):**
the first international run's tracked metrics were **byte-for-byte identical**
to Fixed's (down to 13 decimal places) — not a coincidence of similar quality,
a mathematical certainty of an identical action sequence every step — and
`log_alpha` (the auto-tuned entropy temperature) had exploded to alpha=1.33e10
(domestic's had settled at a sane 21.6). Root cause: `agents/sac.py`'s
temperature update had no bound, so `alpha * log_probs` in the actor loss grew
to swamp the learned Q-values by ~7 orders of magnitude, collapsing the policy
towards whatever `argmax` fell back to numerically. **Whenever a learned
agent's result matches a trivial baseline exactly, diff the actual files —
don't accept "comparable performance" as a coincidence.** Fixed by clamping
`log_alpha` to `[-10, 5]` (alpha in `[~4.5e-5, ~148]`) after every optimizer
step. Verified two ways before committing to the full retrain: (1) a
300-episode smoke test on international specifically (where it broke) showed
alpha climbing to the clamp ceiling and staying there rather than continuing
to explode; (2) pulled the actual action distribution from that smoke-tested
policy (not just the reward) — 4 distinct actions used, small but non-zero,
non-uniform probability gaps between top actions, ruling out lingering
degeneracy. The retrained result (domestic 91.5, international -954.6) is
genuinely distinct from Fixed on both configs (different passenger counts,
different lane-utilization values), not another collapse. Both configs were
retrained for consistency even though only international had broken. See
memory: sac-alpha-runaway for the full writeup.

### Status: nothing deferred — everything in this section is done

- **Rest of Phase 5** (`continuous_state_vector()` encoding): Double DQN,
  REINFORCE, Actor-Critic, PPO, DDPG, SAC — all done, all trained on both
  configs, all verified in the dashboard.
- **Phase 6 — bandits and comparison experiments**: all done. Bandits
  (exp_id 15), TD(0)-vs-MC comparison (exp_id 16 — see
  `results/td0_vs_mc/comparison_summary.json`, no run_log.csv row by design
  since it's a validation analysis over the already-tracked td_learning run,
  not a new control policy), Dyna planning-step comparison (exp_id 17).

With this, every syllabus item through exp_id 19 is trained and tracked. The
only remaining work of any kind is periodic maintenance (e.g. if a new
algorithm is ever added later) — see Section 3 below, which is now genuinely
empty of pending work for the first time since this project started.

**Performance note (2026-07-29):** DDPG and SAC were running 5-6x slower per
episode than Double DQN/Actor-Critic despite comparable per-step network cost,
under 5-8 concurrent training processes. Benchmarked the cause: PyTorch
defaults to 8 intra-op threads, but these networks are tiny (batch 64, hidden
128) — thread synchronization overhead exceeded any parallelism gain.
`torch.set_num_threads(1)` alone gave 2.5-3.6x per-update speedup in isolation;
combined with replacing the per-tensor Python loop in both agents' Polyak
target updates with fused `torch._foreach_` ops (numerically verified
identical, max diff 3e-8), the real relaunched run measured ~5x faster
(DDPG 10.7s/ep -> 2.1s/ep, SAC 13.4s/ep -> 2.9s/ep). Both processes had
produced zero saved results at the time of the restart, so nothing was lost.
Apply this same fix (single-threaded torch + fused Polyak) to any future
small-network off-policy agent trained alongside several others.

## 3. What's next

Nothing is pending. Phases 1-8 are all complete, including every algorithm in
Section 2a above. If a new algorithm is ever added to the syllabus mapping,
see `context.md` Section 6 for the phase breakdown and `context.md`'s syllabus
exp_id mapping table for which number it logs under (don't guess a number
that isn't already listed there — add it to that table first, deliberately,
before logging anything), then follow the Section 4 pattern below.

Two things worth a follow-up pass if this project continues: (1)
`Phase8_Findings_Report.ipynb`'s main comparison tables (`comparison_table()`
in its second code cell) still only cover the original 8 canonical methods —
Finding 4 covers Double DQN specifically, but the rest of Phase 5/6 (REINFORCE,
Actor-Critic, PPO, DDPG, SAC, bandits, Dyna) isn't yet folded into the
notebook's main tables, only into this file. (2) The DP compressed-state
caveat, PPO's rollout-batch fix, and SAC's alpha-clamp fix are all recorded in
inline module docstrings and this file, but haven't been cross-checked against
whether `README.md` needs updating too.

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
  still-climbing international curves. This was Phase 5's opening result and
  motivated the rest of it — the story continues below now that Phase 5/6
  are complete.
- **Final standings across every trained algorithm (international, harder
  config, ranked best to worst by cumulative reward) — DQN is no longer the
  best deep-RL result, DDPG is:**

  | Rank | Method | Reward | Rank | Method | Reward |
  |---|---|---|---|---|---|
  | 1 | DDPG (exp 14) | -467.5 | 9 | Bandit UCB1 (exp 15) | -1148.4 |
  | 2 | PPO (exp 13) | -614.2 | 10 | Actor-Critic (exp 12) | -1268.7 |
  | 3 | Bandit ε-greedy (exp 15) | -842.7 | 11 | Heuristic | -1744.1 |
  | 4 | Bandit Thompson (exp 15) | -941.1 | 12 | DP (Value/Policy Iter., exp 5/6)* | -1792.9 |
  | 5 | SAC (exp 19) | -954.6 | 13 | Dyna-Q n=20 (exp 17) | -2208.2 |
  | 6 | Fixed (baseline) | -1038.9 | 14 | Double DQN (exp 10)** | -2972.1 |
  | 7 | REINFORCE (exp 11) | -1038.9 | 15 | Monte Carlo (exp 3) | -5000.6 |
  | 8 | DQN (exp 9) | -1109.7 | 16 | Q-Learning (exp 8) | -9492.0 |
  | | | | 17 | SARSA (exp 7) | -11745.0 |

  \* compressed state space, not apples-to-apples — see the DP finding above.
  \*\* documented anomaly, not a fair Double-DQN-vs-DQN comparison — see
  Section 2a's writeup. The three best results (DDPG, PPO, and the bandit
  strategies) all post-date DQN and all beat it, which is the expected
  trajectory for Phase 5/6 as a whole, not a reason to doubt DQN's own
  result — DQN was still dramatically better than every tabular/DP method
  that came before it, and its role as Phase 5's proof-of-concept stands.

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
