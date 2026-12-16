from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .foundation import PROFILES, Foundation


# Load the repository-level .env for local development without overriding
# variables already injected by the process or container runtime.
load_dotenv(Path(__file__).resolve().parents[3] / ".env")


def _csv(name: str, default: str = "") -> tuple[str, ...]:
    return tuple(value.strip() for value in os.getenv(name, default).split(",") if value.strip())


@dataclass(frozen=True)
class Settings:
    environment: str = os.getenv("MEDHA_ENV", "development")
    database_url: str = os.getenv("MEDHA_DATABASE_URL", "sqlite:///./medha.db")
    auth_secret: str = os.getenv("MEDHA_AUTH_SECRET", "")
    cors_origins: tuple[str, ...] = _csv("MEDHA_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    foundation_profile: str = os.getenv("MEDHA_FOUNDATION_PROFILE", "").strip()
    ai_provider: str = os.getenv("MEDHA_AI_PROVIDER", "ollama").strip().lower()
    ai_base_url: str = os.getenv("MEDHA_AI_BASE_URL", "").rstrip("/")
    ai_api_key: str = os.getenv("MEDHA_AI_API_KEY", "")
    ai_model: str = os.getenv("MEDHA_MODEL_NAME", "").strip()
    ai_models: tuple[str, ...] = _csv("MEDHA_MODELS")
    embedding_model: str = os.getenv("MEDHA_EMBEDDING_MODEL", "").strip()
    embedding_dimension: int = int(os.getenv("MEDHA_EMBEDDING_DIMENSION", "768"))
    max_upload_bytes: int = int(os.getenv("MEDHA_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    openalex_enabled: bool = os.getenv("MEDHA_OPENALEX_ENABLED", "false").lower() == "true"
    openalex_api_key: str = os.getenv("MEDHA_OPENALEX_API_KEY", "")
    semantic_scholar_api_key: str = os.getenv("MEDHA_SEMANTIC_SCHOLAR_API_KEY", "")
    cookie_secure: bool = os.getenv("MEDHA_COOKIE_SECURE", "false").lower() == "true"
    storage_dir: str = os.getenv("MEDHA_STORAGE_DIR", "./data/private-documents")
    vision_dir: str = os.getenv("MEDHA_VISION_DIR", "")
    native_checkpoint: str = os.getenv("MEDHA_NATIVE_CHECKPOINT", "")
    native_format: str = os.getenv("MEDHA_NATIVE_FORMAT", "decoder")
    native_adapter_sha256: str = os.getenv("MEDHA_NATIVE_ADAPTER_SHA256", "")
    native_device: str = os.getenv("MEDHA_NATIVE_DEVICE", "cpu")
    native_kv_cache_dtype: str = os.getenv("MEDHA_NATIVE_KV_CACHE_DTYPE", "none").strip().lower()
    native_max_tokens: int = int(os.getenv("MEDHA_NATIVE_MAX_TOKENS", "128"))
    registration_enabled: bool = os.getenv("MEDHA_REGISTRATION_ENABLED", "true").lower() == "true"
    require_chat: bool = os.getenv("MEDHA_REQUIRE_CHAT", "false").lower() == "true"
    research_synthesis: bool = os.getenv("MEDHA_RESEARCH_SYNTHESIS", "false").lower() == "true"
    max_users: int = int(os.getenv("MEDHA_MAX_USERS", "100"))
    max_request_bytes: int = int(os.getenv("MEDHA_MAX_REQUEST_BYTES", str(11 * 1024 * 1024)))
    max_response_chars: int = int(os.getenv("MEDHA_MAX_RESPONSE_CHARS", "80000"))
    model_context_tokens: int = int(os.getenv("MEDHA_MODEL_CONTEXT_TOKENS", "4096"))
    max_output_tokens: int = int(os.getenv("MEDHA_MAX_OUTPUT_TOKENS", "512"))

    memory_context_tokens: int = int(os.getenv("MEDHA_MEMORY_CONTEXT_TOKENS", "384"))
    memory_semantic_enabled: bool = os.getenv("MEDHA_MEMORY_SEMANTIC_ENABLED", "false").lower() == "true"

    # Match the scheduler's bounded worker deadline. Chat and sandbox workers use their own defaults.
    factory_repair_limit: int = int(os.getenv("MEDHA_FACTORY_REPAIR_LIMIT", "2"))
    factory_model_timeout_seconds: int = int(os.getenv("MEDHA_FACTORY_MODEL_TIMEOUT_SECONDS", "180"))
    agent_enabled: bool = os.getenv("MEDHA_AGENT_ENABLED", "false").lower() == "true"
    frontier_enabled: bool = os.getenv("MEDHA_FRONTIER_ENABLED", "false").lower() == "true"
    agent_daily_tokens: int = int(os.getenv("MEDHA_AGENT_DAILY_TOKENS", "0"))
    agent_daily_cost_usd: str = os.getenv("MEDHA_AGENT_DAILY_COST_USD", "0")
    agent_global_daily_tokens: int = int(os.getenv("MEDHA_AGENT_GLOBAL_DAILY_TOKENS", "0"))
    agent_global_daily_cost_usd: str = os.getenv("MEDHA_AGENT_GLOBAL_DAILY_COST_USD", "0")
    sandbox_enabled: bool = os.getenv("MEDHA_SANDBOX_ENABLED", "false").lower() == "true"
    sandbox_storage_dir: str = os.getenv("MEDHA_SANDBOX_STORAGE_DIR", "./data/agent-workspaces")
    sandbox_docker_host: str = os.getenv("MEDHA_SANDBOX_DOCKER_HOST", "unix:///var/run/docker.sock")
    agent_prompt_cache_hints: bool = os.getenv("MEDHA_AGENT_PROMPT_CACHE_HINTS", "false").lower() == "true"

    symbol_checkpoint: str = os.getenv("MEDHA_SYMBOL_CHECKPOINT", "")
    symbol_sha256: str = os.getenv("MEDHA_SYMBOL_SHA256", "")
    image_generation_url: str = os.getenv("MEDHA_IMAGE_GENERATION_URL", "").rstrip("/")

    stripe_secret: str = os.getenv("MEDHA_STRIPE_SECRET_KEY", "")
    stripe_price: str = os.getenv("MEDHA_STRIPE_PRICE_ID", "")
    billing_origin: str = os.getenv("MEDHA_BILLING_ORIGIN", "").rstrip("/")
    auth_requests_per_ip_per_minute: int = int(os.getenv("MEDHA_AUTH_REQUESTS_PER_IP_PER_MINUTE", "10"))
    chat_requests_per_ip_per_minute: int = int(os.getenv("MEDHA_CHAT_REQUESTS_PER_IP_PER_MINUTE", "120"))
    chat_requests_per_user_per_minute: int = int(os.getenv("MEDHA_CHAT_REQUESTS_PER_USER_PER_MINUTE", "30"))
    max_concurrent_generations: int = int(os.getenv("MEDHA_MAX_CONCURRENT_GENERATIONS", "1"))
    max_queued_generations: int = int(os.getenv("MEDHA_MAX_QUEUED_GENERATIONS", "4"))
    generation_queue_seconds: float = float(os.getenv("MEDHA_GENERATION_QUEUE_SECONDS", "15"))

    def __post_init__(self) -> None:
        if self.foundation_profile:
            if self.foundation_profile not in PROFILES:
                raise ValueError("Unknown MEDHA_FOUNDATION_PROFILE.")
            model = PROFILES[self.foundation_profile].model
            if self.ai_provider != "ollama" or self.ai_model not in ("", model) or self.ai_models not in ((), (model,)):
                raise ValueError("Foundation profiles require Ollama and no conflicting model selections.")
        if self.native_format not in {"decoder", "unified", "qwen_adapter"}:
            raise ValueError("MEDHA_NATIVE_FORMAT must be decoder, unified or qwen_adapter.")
        if self.native_format == "qwen_adapter" and (
            len(self.native_adapter_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.native_adapter_sha256)
        ):
            raise ValueError("Set MEDHA_NATIVE_ADAPTER_SHA256 to the trusted lowercase SHA-256 digest.")
        if self.ai_provider == "native" and self.native_format == "unified" and len(self.configured_models) > 1:
            raise ValueError("A unified native checkpoint must use one public model name.")
        if not 1 <= self.max_output_tokens < self.chat_window:
            raise ValueError("MEDHA_MAX_OUTPUT_TOKENS must be positive and smaller than the effective model context.")
        for name in ("auth_requests_per_ip_per_minute", "chat_requests_per_ip_per_minute",
                     "chat_requests_per_user_per_minute", "max_concurrent_generations"):
            if getattr(self, name) < 1:
                raise ValueError(f"MEDHA_{name.upper()} must be positive.")
        if self.max_queued_generations < 0:
            raise ValueError("MEDHA_MAX_QUEUED_GENERATIONS must be zero or greater.")
        if self.memory_context_tokens < 0:
            raise ValueError("MEDHA_MEMORY_CONTEXT_TOKENS must be zero or greater.")
        if self.native_kv_cache_dtype not in {"none", "fp16", "bf16"}:
            raise ValueError("MEDHA_NATIVE_KV_CACHE_DTYPE must be none, fp16, or bf16.")
        if not math.isfinite(self.generation_queue_seconds) or self.generation_queue_seconds <= 0:
            raise ValueError("MEDHA_GENERATION_QUEUE_SECONDS must be positive and finite.")

    @property
    def chat_window(self) -> int:
        return min(self.model_context_tokens, 8192)

    @property
    def foundation(self) -> Foundation | None:
        return PROFILES.get(self.foundation_profile)

    @property
    def configured_models(self) -> tuple[str, ...]:
        if self.foundation:
            return (self.foundation.model,)
        names = self.ai_models or ((self.ai_model,) if self.ai_model else ())
        return tuple(dict.fromkeys(name for name in names if name))


settings = Settings()
