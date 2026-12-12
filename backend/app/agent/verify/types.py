"""Small immutable verifier boundaries, populated by trusted worker code."""
from dataclasses import dataclass, field
from typing import Literal

from app.agent.service import content_hash

VERIFIER_VERSION = "1.0.0"


@dataclass(frozen=True)
class VerificationContext:
    candidate: str
    user_id: str
    run_id: str
    project_id: str | None
    criteria_hash: str
    candidate_hash: str
    workspace_hash: str | None
    files: dict[str, str] = field(default_factory=dict)
    passages: dict[str, dict] = field(default_factory=dict)
    file_hashes: dict[str, str] = field(default_factory=dict)

    @property
    def artifact_hash(self) -> str:
        return content_hash({"candidate_hash": self.candidate_hash, "workspace_hash": self.workspace_hash})


@dataclass(frozen=True)
class VerificationOutcome:
    status: Literal["pass", "fail", "inconclusive"]
    code: str
    summary: str
    evidence: dict = field(default_factory=dict)
    limitations: tuple[str, ...] = ()
    assurance: Literal["deterministic", "model_review"] = "deterministic"
