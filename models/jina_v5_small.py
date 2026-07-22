from .base import ModelConfig, register_model

register_model(ModelConfig(
    key="jina-v5-small",
    model_id="jinaai/jina-embeddings-v5-text-small",
    trust_remote_code=True,
    default_dim=1024,
    truncate_dims=[1024, 768, 512, 256, 128, 64, 32],
    supports_task=True,
    default_task="text-matching",
    valid_tasks=["text-matching", "retrieval", "classification", "clustering"],
    supports_prompt_name=True,
    prompt_choices=["query", "document"],
    gpu_bfloat16=True,
    gpu_flash_attn=True,
    description="Jina AI v5 Small 677M, task-specific, Matryoshka 1024→32",
))
