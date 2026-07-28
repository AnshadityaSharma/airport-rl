"""Phase 3 baseline: a simple rule-based lane-management policy.

Rule: if any open lane's queue exceeds `open_threshold`, open a closed
lane (if one exists). Otherwise, if any open lane has been empty for at
least `idle_close_min` simulated minutes, close it (never the last one).
Otherwise, do nothing.

This agent only ever emits actions through the same Discrete action
index AirportSecurityEnv.step() expects -- it never touches env.sim
directly. It tracks which lanes it believes are open/closed itself,
since it's the only actor that ever changes that (redirect and no-op
don't), so it doesn't need the simulation to report lane-open flags back.
"""

import json
from pathlib import Path
from typing import Optional

from agents.base_agent import BaseAgent
from env.gym_wrapper import NOOP, encode_open, encode_close


class HeuristicLaneAgent(BaseAgent):
    name = "baseline_heuristic"
    MODEL_EXTENSION = ".json"

    def __init__(self, max_lanes: int, open_threshold: int = 4, idle_close_min: float = 15.0):
        self.max_lanes = max_lanes
        self.open_threshold = open_threshold
        self.idle_close_min = idle_close_min
        self.lane_open = [True] * max_lanes
        self.idle_since: list[Optional[float]] = [None] * max_lanes

    def on_episode_start(self, info=None) -> None:
        # Every episode starts with a fresh AirportSecuritySim, which opens
        # all lanes by default -- resync our belief to match.
        self.lane_open = [True] * self.max_lanes
        self.idle_since = [None] * self.max_lanes

    def select_action(self, state, info=None) -> int:
        raw = info["raw_state"]
        queue_lengths = raw["queue_lengths"]
        now = raw["time_now"]

        for i in range(self.max_lanes):
            if self.lane_open[i] and queue_lengths[i] == 0:
                if self.idle_since[i] is None:
                    self.idle_since[i] = now
            else:
                self.idle_since[i] = None

        # Priority 1: relieve an overloaded open lane by opening a closed one.
        overloaded = any(
            self.lane_open[i] and queue_lengths[i] > self.open_threshold
            for i in range(self.max_lanes)
        )
        closed_lanes = [i for i in range(self.max_lanes) if not self.lane_open[i]]
        if overloaded and closed_lanes:
            lane_id = closed_lanes[0]
            self.lane_open[lane_id] = True
            self.idle_since[lane_id] = None
            return encode_open(lane_id, self.max_lanes)

        # Priority 2: shed staffing cost by closing the longest-idle lane,
        # as long as it wouldn't leave zero lanes open.
        open_count = sum(self.lane_open)
        idle_candidates = [
            i for i in range(self.max_lanes)
            if self.lane_open[i] and self.idle_since[i] is not None
            and now - self.idle_since[i] >= self.idle_close_min
        ]
        if idle_candidates and open_count > 1:
            lane_id = max(idle_candidates, key=lambda i: now - self.idle_since[i])
            self.lane_open[lane_id] = False
            self.idle_since[lane_id] = None
            return encode_close(lane_id, self.max_lanes)

        return NOOP

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": self.name,
            "params": {
                "max_lanes": self.max_lanes,
                "open_threshold": self.open_threshold,
                "idle_close_min": self.idle_close_min,
            },
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    def load(self, path) -> None:
        with open(path, "r") as f:
            payload = json.load(f)
        params = payload["params"]
        self.max_lanes = params["max_lanes"]
        self.open_threshold = params["open_threshold"]
        self.idle_close_min = params["idle_close_min"]
        self.lane_open = [True] * self.max_lanes
        self.idle_since = [None] * self.max_lanes
