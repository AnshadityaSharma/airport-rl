# Running the Dashboard — A Beginner's Walkthrough

This guide assumes you've never seen this project before and don't know
reinforcement learning. It gets you from a fresh checkout to understanding what
you're looking at.

For a one-paragraph overview of the project, see [README.md](README.md).
For the state of the codebase and how to continue development, see
[PROGRESS.md](PROGRESS.md).

---

## 1. What this project actually simulates

A busy airport security checkpoint over one full day (24 simulated hours).
Passengers arrive at a rate that rises and falls through the day, queue up at
security lanes, and get screened. There are two airports you can pick:

| | Domestic | International |
|---|---|---|
| Security lanes | 5 | 8 |
| Extra immigration stage after security | no | yes (7 desks) |
| Load | lighter | heavier, more variable |
| "Crowded" threshold | queue > 6 | queue > 8 |

An **agent** is a piece of software that manages the checkpoint. Every 10
simulated minutes it makes one decision: open a lane, close a lane, redirect the
next passenger, or do nothing. Different agents were trained with different
algorithms, and they manage the airport very differently. The dashboard lets you
watch them do it.

---

## 2. Setup

You need Python 3.12. From the project folder:

**Create an isolated environment** (recommended, so this project's packages don't
mix with anything else on your machine):

```bash
python -m venv .venv
```

**Activate it.** On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

**Install the dependencies:**

```bash
pip install -r requirements.txt
```

If that fails on `torch`, install it from PyTorch's own package index and then
re-run the line above:

```bash
pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

**Launch the dashboard:**

```bash
streamlit run dashboard/app.py
```

Your browser should open automatically at `http://localhost:8501`. If it doesn't,
open that address yourself. To stop the dashboard later, press `Ctrl+C` in the
terminal.

---

## 3. The controls, one at a time

The dashboard has two tabs. **Playback** runs one agent and shows you what it's
doing moment to moment. **Compare agents** runs several agents and shows how they
stack up.

### Playback tab

- **Config** — which airport to simulate: Domestic (easier) or International
  (harder). This changes the number of lanes, the passenger load, and whether
  there's an immigration stage.
- **Agent** — which trained agent manages the checkpoint. There are 8, described
  in section 5.
- **Eval seed** — see section 4. Leave it at 42 unless you're deliberately
  testing a different day.
- **Playback speed** — how long to pause between decision steps, purely for
  watchability. `0.00` runs as fast as possible; `0.02` (the default) takes a few
  seconds for the full day. This has **no effect on the results** — it only
  changes how fast they're drawn.
- **Run simulation** — starts it. One run = one full simulated day = 144 decision
  steps.

### Compare agents tab

- **Config** — same as above.
- **Eval seed (shared by every agent)** — every agent you pick runs against this
  identical day.
- **Agents to compare** — pick 2 to 4. Defaults to SARSA and DQN, which is the
  most interesting pairing (see the guided tour).
- **Run comparison** — runs them all and shows a table plus four bar charts.

---

## 4. What "eval seed" means, and why it matters

The simulation is random: passengers arrive at random times, and each screening
takes a random amount of time. If it were *truly* random every run, you could
never tell whether Agent A beat Agent B because it's genuinely better, or just
because it happened to get a quieter day.

A **seed** is a number that fixes the randomness. Same seed = the exact same
simulated day, every single time: the same passengers arriving at the same
moments, needing the same screening times. Change the seed and you get a
different — but equally valid — day.

This matters for two reasons:

1. **Reproducibility.** Run Domestic + Fixed at seed 42 today and next week, and
   you'll get precisely the same result. The numbers you see in the dashboard
   match the ones recorded in `results/run_log.csv` for exactly this reason.
2. **Fair comparison.** In Compare mode, every agent runs on the *same* seed, so
   any difference between them comes from the policy, not from luck. This is why
   the comparison is meaningful rather than anecdotal.

Try changing the seed to 7 or 99 and re-running. The exact numbers will move, but
the *pattern* — which agents cope and which collapse — holds.

---

## 5. Reading the per-lane visual

While a simulation runs, the top panel shows one horizontal bar per security lane:

```
Lane 0  ████████████░░░░░░░░░░░░   59   ● Crowded
Lane 4  ░░░░░░░░░░░░░░░░░░░░░░░░    0   ● Closed
Lane 5  ███████████░░░░░░░░░░░░░   55   ● Closed · draining
```

- **The number** is exactly how many people are in that lane right now (people
  waiting, plus the one being screened). This is the truth; the bar is just a
  visual aid.
- **The bar length** is relative to the longest queue seen so far in this run.
  The caption underneath tells you what that maximum currently is. The scale
  grows during a run if things get worse, but never shrinks — so a bar getting
  longer always means the queue genuinely grew.
- **The color** is severity:
  - **Clear** (green) — queue is at most half the crowding threshold. Fine.
  - **Busy** (amber) — between half the threshold and the threshold. Working hard
    but acceptable.
  - **Crowded** (red) — over the threshold. This is the same line the simulation
    itself counts as a crowding violation and penalizes the agent for, so it's a
    real failure, not a cosmetic warning.
  - **Closed** (grey, dimmed) — the agent has closed this lane, so no new
    passengers are being sent to it.

Colors are paired with the number and a status word on every row, so you never
have to rely on color alone. (The specific green/amber/red shades are chosen to
stay distinguishable for the most common forms of color blindness.)

**One thing worth understanding:** "Closed · draining" means the agent closed the
lane *while people were still queued at it*. Closing a lane only stops **new**
arrivals from being routed there — everyone already in line still gets screened.
So a closed lane can keep a long queue for a while. If you see several lanes
closed-and-draining while the open lanes are deep red, you're watching an agent
make a bad call in real time.

Below the lanes you'll also see:

- **Cumulative reward** — the agent's running score. Higher is better; it's
  negative when passengers are waiting a long time or lanes are crowded.
- **Current avg wait**, **Step** (out of 144), and **Open lanes**.
- Two line charts tracking wait time and reward across the day.

---

## 6. Guided tour — do these three runs in order

### Run 1 — Domestic + "Fixed (all lanes open)"

A light day, and the simplest possible policy: open every lane and never touch
anything. Watch the bars stay green almost the whole day.

**Final numbers:** reward ≈ 92, average wait ≈ 0.10 minutes, 0% crowding.

**Takeaway:** when the airport isn't busy, doing nothing clever works fine. Keep
this number in mind — it's the bar every "smart" agent has to beat.

### Run 2 — International + "SARSA"

Now the harder airport, managed by a tabular reinforcement learning agent. Watch
what happens as the day builds: bars go amber, then red, and stay red. Some lanes
sit closed and dimmed while the open ones are overwhelmed.

**Final numbers:** reward ≈ −11,745, average wait ≈ 100 minutes, ~70% crowding.

**Takeaway:** this is a collapse. A hundred-minute average wait would be a
disaster at a real airport. SARSA learned a policy that works on the small
airport but falls apart on the big one — it never got enough experience of the
much larger range of situations the international config produces, so its
decisions in busy states are close to guesswork.

### Run 3 — International + "DQN"

Same airport, same day, same seed — a deep reinforcement learning agent instead.

**Final numbers:** reward ≈ −1,110, average wait ≈ 11 minutes, ~0.6% crowding.

**Takeaway:** roughly a **9× better score and a 9× shorter wait** than SARSA on
the identical day. DQN uses a neural network, which lets it generalize from
situations it has seen to similar ones it hasn't — so it doesn't need to have
visited every possible airport state during training. That's the core finding of
this project.

### Run 4 — Compare tab: International, SARSA + DQN + Monte Carlo

Put all three side by side on the same day. The four bar charts make the ordering
immediate: DQN close to acceptable, Monte Carlo mediocre, SARSA far off the
scale. Each chart is labeled "higher is better" or "lower is better" so you don't
have to remember which direction is good.

---

## 7. The eight agents, briefly

| Agent | What it is |
|---|---|
| **Fixed (all lanes open)** | Not learned at all — opens every lane and never acts. The naive baseline. |
| **Heuristic (rule-based)** | Hand-written rules: open a lane when a queue gets long, close one when it's been idle. No learning. |
| **Q-Learning** | Classic tabular RL. Learns a value for every situation-action pair it encounters. |
| **SARSA** | Like Q-Learning but learns from the actions it actually takes rather than the best available one. |
| **Monte Carlo** | Learns only from complete days rather than step by step. |
| **Value Iteration** / **Policy Iteration** | Classical dynamic programming. ⚠️ These solve a deliberately *simplified* version of the problem (they can't see individual lanes, only totals), so their scores aren't directly comparable to the others — see PROGRESS.md. |
| **DQN** | Deep RL — a neural network instead of a lookup table. The best performer on the hard config. |

---

## 8. If something goes wrong

- **`ModuleNotFoundError`** — the virtual environment probably isn't activated,
  or `pip install -r requirements.txt` didn't finish. Re-do section 2.
- **A pandas import error mentioning DLLs or a security policy** — install the
  pinned version: `pip install pandas==2.2.3`. This is a known Windows issue with
  newer pandas builds, not a bug in this project.
- **"No trained model at results/..."** — that agent hasn't been trained for that
  config yet. Every agent listed above is already trained for both configs, so
  this shouldn't happen on a complete checkout.
- **Port 8501 already in use** — a previous dashboard is still running. Close it,
  or launch on another port: `streamlit run dashboard/app.py --server.port 8502`.
