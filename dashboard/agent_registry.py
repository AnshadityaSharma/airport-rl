"""Phase 7: agent registry for the dashboard -- maps a human-readable
display name to how to build and load that agent, reusing the exact
same classes every training script already uses. The only per-agent
differences are obs_type and constructor args, both driven by what the
class itself already needs -- no special-casing in the dashboard code.
"""

from pathlib import Path
from typing import Tuple

from agents.base_agent import BaseAgent
from agents.fixed_policy_agent import FixedPolicyAgent
from agents.heuristic_agent import HeuristicLaneAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.monte_carlo import MonteCarloAgent
from agents.dp_value_iteration import ValueIterationAgent
from agents.dp_policy_iteration import PolicyIterationAgent
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.reinforce import ReinforceAgent
from agents.actor_critic import ActorCriticAgent
from agents.ppo import PPOAgent
from agents.ddpg import DDPGAgent
from agents.sac import SACAgent
from agents.bandits import EpsilonGreedyBanditAgent, UCBBanditAgent, ThompsonSamplingBanditAgent
from agents.dyna_q import DynaQAgent
from env.gym_wrapper import AirportSecurityEnv

RESULTS_DIR = Path("results")

# Keys are ordered to match the course syllabus's table of contents (see
# memory: syllabus-exp-id-mapping) -- baselines first, then experiments in
# syllabus order -- not alphabetically or by build order. Dict insertion
# order is what drives the dashboard dropdown's display order, so this
# ordering IS the dropdown ordering; don't reorder without also checking
# dashboard/app.py's default selections still refer to valid keys.
AGENT_REGISTRY = {
    "Baseline: Fixed policy": {
        "obs_type": "continuous",
        "build": lambda env: FixedPolicyAgent(),
    },
    "Baseline: Heuristic rule": {
        "obs_type": "continuous",
        "build": lambda env: HeuristicLaneAgent(max_lanes=env.max_lanes),
    },
    "Exp 3: Grid World - Monte Carlo": {
        "obs_type": "discrete",
        "build": lambda env: MonteCarloAgent(max_lanes=env.max_lanes, n_actions=env.action_space.n),
    },
    "Exp 5: Implementing Value Iteration agents": {
        "obs_type": "continuous",
        "build": lambda env: ValueIterationAgent(),
    },
    "Exp 6: Policy Iteration for the Grid World": {
        "obs_type": "continuous",
        "build": lambda env: PolicyIterationAgent(),
    },
    "Exp 7: TD SARSA - Taxi-v2": {
        "obs_type": "discrete",
        "build": lambda env: SarsaAgent(max_lanes=env.max_lanes, n_actions=env.action_space.n),
    },
    "Exp 8: Q-Learning - Taxi-v2": {
        "obs_type": "discrete",
        "build": lambda env: QLearningAgent(max_lanes=env.max_lanes, n_actions=env.action_space.n),
    },
    "Exp 9: DQN - implementation - financial markets": {
        "obs_type": "continuous",
        "build": lambda env: DQNAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n),
    },
    "Exp 10: Double DQN": {
        "obs_type": "continuous",
        "build": lambda env: DoubleDQNAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n),
    },
    "Exp 11: REINFORCE": {
        "obs_type": "continuous",
        "build": lambda env: ReinforceAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n),
    },
    "Exp 12: Actor-Critic (A2C)": {
        "obs_type": "continuous",
        "build": lambda env: ActorCriticAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n),
    },
    "Exp 13: PPO": {
        "obs_type": "continuous",
        "build": lambda env: PPOAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n),
    },
    # Non-canonical discrete-action adaptation, not textbook continuous-control
    # DDPG -- see agents/ddpg.py module docstring. Label says so every time
    # it's picked, not just in code comments/PROGRESS.md.
    "Exp 14: DDPG (discrete-action adaptation)": {
        "obs_type": "continuous",
        "build": lambda env: DDPGAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n),
    },
    # Bandit-restricted full env (design confirmed with the user 2026-07-29) --
    # see agents/bandits.py module docstring for the non-stationary-reward
    # caveat. Three exploration strategies, same syllabus item (15).
    "Exp 15: Bandit (Epsilon-greedy)": {
        "obs_type": "discrete",
        "build": lambda env: EpsilonGreedyBanditAgent(max_lanes=env.max_lanes),
    },
    "Exp 15: Bandit (UCB1)": {
        "obs_type": "discrete",
        "build": lambda env: UCBBanditAgent(max_lanes=env.max_lanes),
    },
    "Exp 15: Bandit (Thompson Sampling)": {
        "obs_type": "discrete",
        "build": lambda env: ThompsonSamplingBanditAgent(max_lanes=env.max_lanes),
    },
    # Canonical planning_steps=20 run -- see agents/dyna_q.py and
    # train_dyna.py; the full 0/5/20/50 planning-step sweep is a separate
    # analysis (results/dyna/<config>_planning<N>/), not in this dropdown.
    "Exp 17: Dyna-Q (planning_steps=20)": {
        "obs_type": "discrete",
        "build": lambda env: DynaQAgent(max_lanes=env.max_lanes, n_actions=env.action_space.n, planning_steps=20),
    },
    "Exp 19: SAC (discrete)": {
        "obs_type": "continuous",
        "build": lambda env: SACAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n),
    },
}


def load_agent(display_name: str, config_name: str, config_path: str) -> Tuple[BaseAgent, AirportSecurityEnv]:
    """Build the env at the right obs_type for this agent, construct it,
    and load its trained model from results/<agent.name>/<config_name>/
    model<ext> -- the exact same layout runner/experiment_tracking.py
    writes for every algorithm.
    """
    spec = AGENT_REGISTRY[display_name]
    env = AirportSecurityEnv(config_path, obs_type=spec["obs_type"])
    agent = spec["build"](env)
    model_path = RESULTS_DIR / agent.name / config_name / f"model{agent.MODEL_EXTENSION}"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model at {model_path} -- has {display_name} been trained "
            f"on the {config_name} config yet?"
        )
    agent.load(model_path)
    return agent, env
