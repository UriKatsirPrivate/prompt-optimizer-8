import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    """Runtime configuration, read from the environment.

    Auth is always Vertex AI (GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION +
    ADC or service identity) — the client is constructed with vertexai=True.
    """

    model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_MODEL", "gemini-helium")
    )
    max_concurrency: int = field(
        default_factory=lambda: int(os.environ.get("GEMINI_MAX_CONCURRENCY", "5"))
    )
    max_critic_revisions: int = 2
    test_prompt_max_output_tokens: int = field(
        default_factory=lambda: int(
            os.environ.get("TEST_PROMPT_MAX_OUTPUT_TOKENS", "2048")
        )
    )
    rate_limit_rpm: int = field(
        default_factory=lambda: int(os.environ.get("RATE_LIMIT_RPM", "30"))
    )


def get_settings() -> Settings:
    return Settings()
