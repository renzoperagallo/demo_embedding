# AGENTS.md - Contexto del Proyecto Embedding Unificado

## Descripción General

Servicio unificado de generación de embeddings de texto con soporte para múltiples modelos a través de un sistema de registry modular. Cada modelo se define como una configuración declarativa (`ModelConfig`) y se registra en el sistema. Agregar un modelo nuevo solo requiere crear un archivo en `models/` e importarlo en `__init__.py`.

---

## Modelos Registrados

| Clave | Model ID | Params | Dim | Matryoshka | Tareas |
|-------|----------|--------|-----|------------|--------|
| `jina-v2-es` | `jinaai/jina-embeddings-v2-base-es` | 200M | 768 | No | No |
| `granite-311m` | `ibm-granite/granite-embedding-311m-multilingual-r2` | 311M | 768 | 768→128 | No |
| `granite-97m` | `ibm-granite/granite-embedding-97m-multilingual-r2` | 97M | 384 | No | No |
| `jina-v5-small` | `jinaai/jina-embeddings-v5-text-small` | 677M | 1024 | 1024→32 | Sí |

---

## Arquitectura del Registry

### `models/base.py` — Core

```python
@dataclass
class ModelConfig:
    key: str                      # Identificador único (e.g., "jina-v2-es")
    model_id: str                 # HuggingFace model ID
    description: str              # Descripción legible
    trust_remote_code: bool       # Requiere código custom de HF
    default_dim: int              # Dimensión por defecto
    truncate_dims: list           # Dimensiones Matryoshka válidas (vacío = no soporta)
    supports_task: bool           # Usa task-specific encoding
    default_task: Optional[str]   # Tarea por defecto si supports_task
    valid_tasks: list             # Tareas válidas
    supports_prompt_name: bool    # Usa prompt_name (solo retrieval)
    prompt_choices: list          # Valores válidos de prompt_name
    gpu_bfloat16: bool            # Activar bfloat16 en GPU
    gpu_flash_attn: bool          # Activar flash-attention-2 en GPU
```

### `REGISTRY` — Dict global

```python
REGISTRY: dict[str, ModelConfig] = {}
```

Funciones:
- `register_model(config)` — registra un modelo
- `get_model_config(key)` — obtiene config o error si no existe
- `list_models()` — lista de keys
- `list_models_with_descriptions()` — lista con descripciones

### Cada modelo = un archivo

```python
# models/mi_modelo.py
from .base import ModelConfig, register_model

register_model(ModelConfig(
    key="mi-modelo",
    model_id="org/modelo",
    default_dim=512,
    trust_remote_code=True,
    ...
))
```

**Para registrar un modelo nuevo:**
1. Crear `models/nuevo.py` con `register_model()`
2. Agregar `from . import nuevo` en `models/__init__.py`
3. Ya está disponible en todos los scripts

---

## Cómo Funcionan los Scripts

### `scripts/embed.py` y `scripts/embed_batch.py`

Flujo:
1. Parsean `--model <key>` del CLI
2. Obtienen `ModelConfig` vía `get_model_config(key)`
3. Validan argumentos contra la config (`validate_args_with_config`)
4. Cargan el modelo con los kwargs apropiados
5. Construyen los `encode_kwargs` según la config
6. Ejecutan `model.encode(**encode_kwargs)`

**kwargs de encode según modelo:**

| Campo en config | kwargs en encode() |
|----------------|-------------------|
| `supports_task=True` | `task=args.task` |
| `supports_task + prompt_name` | `prompt_name=args.prompt_name` |
| `truncate_dims` | `truncate_dim=args.truncate_dim` |

**kwargs de carga del modelo según config:**

| Campo en config | kwargs en SentenceTransformer() |
|----------------|-------------------------------|
| `trust_remote_code=True` | `trust_remote_code=True` |
| `gpu_bfloat16=True` + GPU | `model_kwargs={"dtype": torch.bfloat16}` |
| `gpu_flash_attn=True` + flash_attn instalado | `config_kwargs={"_attn_implementation": "flash_attention_2"}` |

---

## Checkpoint (embed_batch.py)

Incluye metadatos del modelo:

```json
{
  "model_key": "jina-v5-small",
  "model_id": "jinaai/jina-embeddings-v5-text-small",
  "task": "retrieval",
  "prompt_name": "document",
  "truncate_dim": 512,
  "output_dim": 512
}
```

---

## Comandos Makefile

| Comando | Descripción |
|---------|-------------|
| `make install` | Instala dependencias |
| `make list-models` | Lista modelos disponibles |
| `make run MODEL=X INPUT=X OUTPUT=X` | Single-file embedder |
| `make convert INPUT=X` | CSV → Parquet |
| `make run-batch MODEL=X INPUT=X` | Batch processing |
| `make resume MODEL=X INPUT=X` | Reanuda batch |
| `make status INPUT=X` | Muestra checkpoint |
| `make clean` | Elimina venv + build |
| `make clean-batch INPUT=X` | Elimina batch de un archivo |

---

## Dependencias

```
pandas>=2.0
openpyxl>=3.1
torch>=2.0
transformers>=4.41
sentence-transformers>=5.0
pyarrow>=15.0
psutil>=5.9
peft>=0.15.2
```

Opcional (GPU): `flash-attn`

---

## Notas para Agentes

- **Nunca hardcodear el modelo.** Siempre usar `get_model_config(key)` del registry.
- El registry es la fuente de verdad para capacidades de cada modelo.
- `validate_args_with_config()` verifica que los argumentos CLI sean compatibles con el modelo.
- `encode()` siempre usa `inputs=` keyword (compatible con todos los modelos).
- Los modelos sin `supports_task` no reciben el parámetro `task` en encode.
- Los modelos sin `truncate_dims` rechazan `--truncate-dim`.
- flash-attention-2 solo se activa si `gpu_flash_attn=True` Y `flash_attn` está instalado.
- bfloat16 solo se activa si `gpu_bfloat16=True` Y dispositivo es CUDA.
- El checkpoint guarda `model_key`, `model_id`, `task`, `prompt_name`, `truncate_dim`, `output_dim`.
- Para usar `models/` como módulo Python, ejecutar los scripts desde la raíz del proyecto.
