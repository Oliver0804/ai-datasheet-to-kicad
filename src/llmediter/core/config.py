"""Application configuration using pydantic-settings."""

from pathlib import Path

from pydantic_settings import BaseSettings

from llmediter.core.models import AIProviderConfig


class AppConfig(BaseSettings):
    """Application-wide configuration loaded from environment or .env file."""

    kicad_cli_path: str = "kicad-cli"
    output_dir: str = "./output"
    temp_dir: str = "/tmp/ai-datasheet-to-kicad"

    ai_provider: str = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-5.2"
    glm_api_key: str = ""
    glm_model: str = "glm-4.7"
    glm_base_url: str = "https://open.bigmodel.cn/api/paas/v4"

    model_config = {
        "env_prefix": "LLMEDITER_",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    def get_ai_config(self) -> AIProviderConfig:
        """Build AIProviderConfig from current settings."""
        if self.ai_provider == "openai":
            return AIProviderConfig(
                provider_key="openai",
                api_key=self.openai_api_key,
                base_url="https://api.openai.com/v1",
                model=self.openai_model,
            )
        return AIProviderConfig(
            provider_key="glm_cn",
            api_key=self.glm_api_key,
            base_url=self.glm_base_url,
            model=self.glm_model,
        )

    def ensure_dirs(self) -> None:
        """Create output and temp directories if they don't exist."""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.temp_dir).mkdir(parents=True, exist_ok=True)
