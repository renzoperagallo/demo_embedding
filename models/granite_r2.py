from .base import ModelConfig, register_model

register_model(ModelConfig(
    key="granite-311m",
    model_id="ibm-granite/granite-embedding-311m-multilingual-r2",
    default_dim=768,
    truncate_dims=[768, 512, 384, 256, 128],
    description="IBM Granite 311M, Matryoshka 768→128, 32K contexto",
))

register_model(ModelConfig(
    key="granite-97m",
    model_id="ibm-granite/granite-embedding-97m-multilingual-r2",
    default_dim=384,
    description="IBM Granite 97M compacto, 384-dim fijo, máxima velocidad",
))
