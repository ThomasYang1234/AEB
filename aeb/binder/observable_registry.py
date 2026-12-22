"""Runtime observable resolution and coverage auditing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ObservableResolution:
    feature_key: str
    available: bool
    value: Any
    source: str


class ObservableRegistry:
    def __init__(self, values: Mapping[str, Any], supported: Iterable[str] = ()):
        self.values = dict(values)
        self.supported = set(supported)

    def resolve(self, key: str) -> ObservableResolution:
        if key in self.values:
            return ObservableResolution(key, self.values[key] is not None, self.values[key], "runtime_context")
        current: Any = self.values
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return ObservableResolution(key, False, None, "unavailable")
            current = current[part]
        return ObservableResolution(key, current is not None, current, "runtime_context")

    def coverage(self, keys: Iterable[str]) -> tuple[float, tuple[str, ...]]:
        rows = [self.resolve(item) for item in sorted(set(keys))]
        missing = tuple(item.feature_key for item in rows if not item.available)
        return ((len(rows) - len(missing)) / len(rows) if rows else 1.0, missing)
