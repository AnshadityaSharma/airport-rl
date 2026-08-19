# Airport Security Queue Management — RL Project

A single custom SimPy-based airport security simulation used as one reusable reinforcement learning environment: every algorithm from the course syllabus (Q-Learning, SARSA, DQN, PPO, DDPG, etc.) is trained and evaluated against this environment instead of the standard Grid World / Taxi-v2 / Mario / financial-markets environments the syllabus originally pairs them with — a substitution explicitly approved by the course instructor. Two configs are provided: a lighter **domestic** airport and a heavier **international** one (more checkpoints, an added immigration/customs stage, higher variance and load).

## Setup

```bash
pip install -r requirements.txt
```

PyTorch's CPU build isn't on PyPI proper, so if that doesn't resolve `torch`, install it from its own index:

```bash
pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

## Run the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard has three tabs: **Playback** (run one agent and watch each lane's queue, wait time, and reward update live through a simulated day), **Compare agents** (run 2-4 agents on the same simulated day and see their metrics side by side), and **Exp 4: Grid World - TD** (a small panel for TD(0), the one algorithm that predicts a policy's value rather than controlling the checkpoint, so it doesn't fit the other two tabs).

**New to the project?** [RUN.md](RUN.md) is a step-by-step walkthrough — setup, what every control does, how to read the per-lane display, and a guided tour that builds up the project's main findings across five runs.

## Open the findings report

`Phase8_Findings_Report.ipynb` is the project's findings deliverable — open it in Jupyter, JupyterLab, or any IDE with notebook support:

```bash
jupyter notebook Phase8_Findings_Report.ipynb
```

It's re-runnable: every table and figure is generated live from `results/`, so re-executing it after any future training run reflects current results rather than a frozen snapshot:

```bash
jupyter nbconvert --to notebook --execute --inplace Phase8_Findings_Report.ipynb
```

## Continuing the work

See [PROGRESS.md](PROGRESS.md) for a full cold-start handoff — every algorithm's status and key findings, and the exact pattern to follow when adding a new one.
