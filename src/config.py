from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    azure_openai_endpoint: str
    azure_openai_api_key: SecretStr
    azure_openai_api_version: str = "2024-02-15-preview"
    azure_openai_chat_deployment_name: str
    azure_openai_embedding_deployment_name: str | None = None

    tavily_api_key: SecretStr

    max_tool_iterations: int = Field(default=8, ge=1, le=20)

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "personal-research-agent"

    def activate_langsmith(self) -> None:
        """Wire LangSmith env vars so langchain auto-traces. No-op if disabled or no key."""
        import os

        if not self.langsmith_tracing or self.langsmith_api_key is None:
            return
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_PROJECT"] = self.langsmith_project


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]


if __name__ == "__main__":
    s = get_settings()
    print(f"endpoint     = {s.azure_openai_endpoint}")
    print(f"deployment   = {s.azure_openai_chat_deployment_name}")
    print(f"api_version  = {s.azure_openai_api_version}")
    print(f"max_iter     = {s.max_tool_iterations}")
    print(f"langsmith    = {s.langsmith_tracing}")
