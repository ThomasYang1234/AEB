from __future__ import annotations


class SemanticBudget:
    def __init__(self, calls: int, input_tokens: int, output_tokens: int):
        self.limits = (calls, input_tokens, output_tokens)
        self.used = [0, 0, 0]

    def charge(self, input_tokens: int, output_tokens: int) -> None:
        """Backward-compatible atomic charge for one provider attempt."""
        self.reserve_call(input_tokens)
        self.charge_output(output_tokens)

    def reserve_call(self, input_tokens: int) -> None:
        proposed = [
            self.used[0] + 1, self.used[1] + input_tokens,
            self.used[2],
        ]
        if proposed[0] > self.limits[0]:
            raise RuntimeError(
                "LEARNER_CALL_BUDGET_EXCEEDED: semantic provider physical "
                f"call limit {proposed[0]}>{self.limits[0]}"
            )
        if proposed[1] > self.limits[1]:
            raise RuntimeError(
                "TRAJECTORY_OUTSIDE_DECLARED_RESOURCE_ENVELOPE: cumulative "
                f"semantic input estimate {proposed[1]}>{self.limits[1]}"
            )
        self.used = proposed

    def charge_output(self, output_tokens: int) -> None:
        proposed = [
            self.used[0], self.used[1], self.used[2] + output_tokens,
        ]
        if proposed[2] > self.limits[2]:
            raise RuntimeError(
                "TRAJECTORY_OUTSIDE_DECLARED_RESOURCE_ENVELOPE: cumulative "
                f"semantic output estimate {proposed[2]}>{self.limits[2]}"
            )
        self.used = proposed
