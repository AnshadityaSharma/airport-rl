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
from env.gym_wrapper import AirportSecurityEnv

RESULTS_DIR = Path("results")

AGENT_REGISTRY = {
    "Fixed (all lanes open)": {
        "obs_type": "continuous",
        "build": lambda env: FixedPolicyAgent(),
    },
    "Heuristic (rule-based)": {
        "obs_type": "continuous",
        "build": lambda env: HeuristicLaneAgent(max_lanes=env.max_lanes),
    },
    "Q-Learning": {
        "obs_type": "discrete",
        "build": lambda env: QLearningAgent(max_lanes=env.max_lanes, n_actions=env.action_space.n),
    },
    "SARSA": {
        "obs_type": "discrete",
        "build": lambda env: SarsaAgent(max_lanes=env.max_lanes, n_actions=env.action_space.n),
    },
    "Monte Carlo": {
        "obs_type": "discrete",
        "build": lambda env: MonteCarloAgent(max_lanes=env.max_lanes, n_actions=env.action_space.n),
    },
    "Value Iteration": {
        "obs_type": "continuous",
        "build": lambda env: ValueIterationAgent(),
    },
    "Policy Iteration": {
        "obs_type": "continuous",
        "build": lambda env: PolicyIterationAgent(),
    },
    "DQN": {
        "obs_type": "continuous",
        "build": lambda env: DQNAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n),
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
