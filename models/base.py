import sys
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    key: str
    model_id: str
    description: str
    trust_remote_code: bool = False
    default_dim: int = 768
    truncate_dims: list = field(default_factory=list)
    supports_task: bool = False
    default_task: Optional[str] = None
    valid_tasks: list = field(default_factory=list)
    supports_prompt_name: bool = False
    prompt_choices: list = field(default_factory=list)
    gpu_bfloat16: bool = False
    gpu_flash_attn: bool = False


REGISTRY: dict[str, ModelConfig] = {}


def register_model(config: ModelConfig) -> None:
    REGISTRY[config.key] = config


def get_model_config(key: str) -> ModelConfig:
    if key not in REGISTRY:
        keys = ", ".join(REGISTRY.keys())
        print(f"ERROR: Modelo '{key}' no encontrado. Disponibles: {keys}")
        sys.exit(1)
    return REGISTRY[key]


def list_models() -> list[str]:
    return list(REGISTRY.keys())


def list_models_with_descriptions() -> list[str]:
    lines = []
    for key, cfg in REGISTRY.items():
        lines.append(f"  {key:20s} — {cfg.description} (dim={cfg.default_dim})")
    return lines
