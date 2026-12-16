"""Reviewed, local Ollama chat models. The digest covers the full model manifest."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Foundation:
    model: str
    digest: str


PROFILES = {
    "qwen3-4b": Foundation("qwen3:4b-instruct",
                           "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"),
    "qwen25-7b": Foundation("qwen2.5:7b",
                            "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"),
}
