from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TradingEnv:
    """
    Minimal RL-style environment (no gym dependency) for discrete actions {-1,0,1}.

    State: features[t] (caller provides), plus current position.
    Reward: position * return[t] - trade_cost(position change)

    This is intentionally small; to use with common RL libs, wrap this in a Gymnasium Env
    and consider observation normalization + randomized episode starts.
    """

    features: np.ndarray  # [T, F]
    returns: np.ndarray  # [T] close-to-close returns aligned to features
    cost_bps: float = 1.5
    trade_size: float = 10_000.0

    t: int = 0
    position: int = 0
    done: bool = False

    def reset(self, *, start: int = 0) -> np.ndarray:
        self.t = int(start)
        self.position = 0
        self.done = False
        return self._obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")

        action = int(np.clip(action, -1, 1))
        dpos = abs(action - self.position)
        cost = dpos * self.trade_size * (self.cost_bps / 10_000.0)
        reward = float(self.position * self.trade_size * float(self.returns[self.t]) - cost)

        self.position = action
        self.t += 1
        if self.t >= len(self.features):
            self.done = True

        return self._obs(), reward, self.done, {"t": self.t, "position": self.position, "cost": cost}

    def _obs(self) -> np.ndarray:
        if self.t >= len(self.features):
            # terminal obs
            return np.zeros((self.features.shape[1] + 1,), dtype=np.float32)
        x = self.features[self.t].astype(np.float32, copy=False)
        return np.concatenate([x, np.array([self.position], dtype=np.float32)], axis=0)

