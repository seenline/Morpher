"""Load model configuration, packaged resources and prompt instructions."""

import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from urllib.parse import urlparse

import tomllib

PROPOSAL_PURPOSES = frozenset({"fresh_generation"})
_PACKAGE = Path(__file__).resolve().parents[1]
_SOURCE_ROOT = _PACKAGE.parents[1]


def asset_dir(name):
    packaged = _PACKAGE / name
    return packaged if packaged.is_dir() else _SOURCE_ROOT / name


def config_file():
    packaged = _PACKAGE / "config.json"
    return packaged if packaged.is_file() else _SOURCE_ROOT / "config.json"


def benchmark_resources(benchmark):
    return asset_dir("resources") / benchmark


def read_env(path: Path):
    result = {}
    if path.exists():
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                result[key.strip()] = value.strip().strip('"').strip("'")
    return result


@dataclass(frozen=True)
class ModelConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str = "deepseek-flash"
    timeout_sec: float = 180
    max_output_tokens: int = 32768
    transport_attempts: int = 2
    reasoning_effort: str = "low"
    reasoning_format: str = "thinking"
    generation_reasoning_effort: str | None = None

    def __post_init__(self):
        if urlparse(self.base_url).scheme not in {"http", "https"} or not self.api_key.strip():
            raise ValueError("OPENAI_BASE_URL and OPENAI_API_KEY are required")
        if self.timeout_sec <= 0 or self.transport_attempts < 1 or self.max_output_tokens < 1:
            raise ValueError("invalid model resource configuration")
        if self.reasoning_effort not in {"disabled", "low", "high", "max"}:
            raise ValueError("unsupported configured reasoning effort")
        if self.generation_reasoning_effort is not None and self.generation_reasoning_effort not in {"disabled", "low", "high", "max"}:
            raise ValueError("unsupported generation reasoning effort")
        if self.reasoning_format not in {"thinking", "reasoning_effort", "glm", "gpt"}:
            raise ValueError("set the provider's explicit reasoning request format")

    def reasoning_for(self, purpose):
        if self.generation_reasoning_effort is not None and purpose in PROPOSAL_PURPOSES:
            return self.generation_reasoning_effort
        return self.reasoning_effort


def load_model(env_path=None):
    path = Path(env_path) if env_path is not None else Path.cwd() / ".env"
    if env_path is not None and not path.is_file():
        raise FileNotFoundError(path)
    profile = read_env(path)
    env = {**profile, **os.environ}
    provider_format = profile.get("OPENAI_REASONING_FORMAT")
    dedicated_profile = provider_format in {"glm", "gpt"}
    model_env = profile if dedicated_profile else env
    if dedicated_profile and not model_env.get("OPENAI_MODEL"):
        raise ValueError(f"The {provider_format} profile requires OPENAI_MODEL")
    return ModelConfig(model_env.get("OPENAI_BASE_URL", ""), model_env.get("OPENAI_API_KEY", ""),
                        model_env.get("OPENAI_MODEL", "deepseek-flash"),
                        max_output_tokens=int(model_env.get("OPENAI_MAX_OUTPUT_TOKENS", "32768")),
                        reasoning_effort=model_env.get("OPENAI_REASONING_EFFORT", "low"),
                        reasoning_format=model_env.get("OPENAI_REASONING_FORMAT", "thinking"))


@cache
def _sections(group: str) -> dict[str, str]:
    with (asset_dir("skills") / (group + ".toml")).open("rb") as file:
        return tomllib.load(file)


def skill_text(group: str, section: str) -> str:
    return _sections(group)[section]
