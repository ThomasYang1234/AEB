from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SemanticBackendConfig:
    provider: str
    model: str
    prompt_version: str
    schema_version: str
    timeout_seconds: float = 30.0
    max_invalid_json_retries: int = 1
    max_calls: int = 8
    max_input_tokens: int = 80_000
    max_output_tokens: int = 20_000
    production: bool = False

    def __post_init__(self) -> None:
        if not all((self.provider, self.model, self.prompt_version, self.schema_version)):
            raise ValueError("semantic backend configuration is incomplete")
        if self.max_invalid_json_retries < 0:
            raise ValueError("retry count cannot be negative")
