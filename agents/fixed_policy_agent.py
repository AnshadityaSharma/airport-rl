"""Phase 2's "all lanes open" baseline, formalized as a real BaseAgent.

It has nothing to learn and nothing to save, but existing as a proper
agent means it can flow through the exact same evaluate() / tracking /
verbose-episode machinery as every other agent, instead of needing its
own bespoke loop the way compare_configs.py originally had.
"""

import json
from pathlib import Path
from typing import Any, Optional

from agents.base_agent import BaseAgent
from env.gym_wrapper import NOOP


class FixedPolicyAgent(BaseAgent):
    name = "baseline_fixed"
    MODEL_EXTENSION = ".json"

    def select_action(self, state: Any, info: Optional[dict] = None) -> int:
        return NOOP

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"agent_type": self.name, "params": {}}, f, indent=2)

    def load(self, path) -> None:
        pass  # no parameters -- always no-op regardless of what's on disk
