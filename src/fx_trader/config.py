from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]

    @staticmethod
    def from_yaml(path: str | Path) -> "Config":
        return Config(raw=load_yaml(path))

    def get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def artifacts_dir(self) -> Path:
        return Path(self.get("artifacts", "dir", default="artifacts"))

