from .base import ModelConfig, register_model

register_model(ModelConfig(
    key="jina-v2-es",
    model_id="jinaai/jina-embeddings-v2-base-es",
    trust_remote_code=True,
    default_dim=768,
    description="Jina AI v2 bilingüe español-inglés, 200M params",
))
