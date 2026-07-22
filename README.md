# Embedding Service Unificado

Servicio de generación de embeddings de texto con soporte para múltiples modelos de forma modular y extensible.

---

## Requisitos

- Python 3.9+
- GPU NVIDIA con CUDA (opcional, acelera ~10x)

---

## Instalación

```bash
make install
```

---

## Modelos Disponibles

| Clave | Parámetros | Dim | Matryoshka | Tareas | Licencia |
|-------|-----------|-----|------------|--------|----------|
| `jina-v2-es` | 200M | 768 | No | — | Apache 2.0 |
| `granite-311m` | 311M | 768 | 768→128 | — | Apache 2.0 |
| `granite-97m` | 97M | 384 | No | — | Apache 2.0 |
| `jina-v5-small` | 677M | 1024 | 1024→32 | Sí | CC BY-NC 4.0 |

Para ver la lista completa con descripciones:

```bash
make list-models
```

### Agregar un modelo nuevo

1. Crear `models/mi_nuevo_modelo.py` con una llamada a `register_model()`
2. Importarlo en `models/__init__.py`
3. Ya funciona en todos los scripts

---

## Modos de Operación

### Script Original (Archivos Pequeños — CSV, XLSX o Parquet)

```bash
make run MODEL=jina-v2-es INPUT=data/archivo.csv OUTPUT=build/salida.parquet
make run MODEL=granite-311m INPUT=data/archivo.parquet OUTPUT=build/salida.parquet TRUNCATE_DIM=384
make run MODEL=granite-97m INPUT=data/archivo.csv OUTPUT=build/salida.parquet
make run MODEL=jina-v5-small INPUT=data/archivo.xlsx OUTPUT=build/salida.parquet TASK=retrieval PROMPT_NAME=document
```

### Batch Processing (Archivos Grandes)

```bash
# 1. Convertir CSV a Parquet
make convert INPUT=data/archivo.csv

# 2. Procesar por lotes con el modelo elegido
make run-batch MODEL=jina-v2-es INPUT=data/archivo.parquet
make run-batch MODEL=granite-311m INPUT=data/archivo.parquet TRUNCATE_DIM=384
make run-batch MODEL=granite-97m INPUT=data/archivo.parquet
make run-batch MODEL=jina-v5-small INPUT=data/archivo.parquet TASK=retrieval PROMPT_NAME=document

# 3. Reanudar si se interrumpe
make resume MODEL=jina-v2-es INPUT=data/archivo.parquet

# 4. Ver estado
make status INPUT=data/archivo.parquet
```

---

## Argumentos

| Argumento | Default | Descripción |
|-----------|---------|-------------|
| `MODEL` | *requerido* | Modelo a usar: `jina-v2-es`, `granite-311m`, `granite-97m`, `jina-v5-small` |
| `INPUT` | *requerido* | Archivo CSV/XLSX/Parquet de entrada |
| `OUTPUT` | *requerido* (solo `run`) | Ruta de salida Parquet |
| `LOT` | 1000 | Filas por lote (batch processing) |
| `BATCH` | 64 | Batch size para inferencia |
| `DEVICE` | auto | `auto`, `cpu`, `cuda` |
| `RETRIES` | 5 | Reintentos por lote antes de fallar |
| `TRUNCATE_DIM` | (model default) | Truncado Matryoshka (varía por modelo) |
| `TASK` | (model default) | Tarea de embedding (solo `jina-v5-small`) |
| `PROMPT_NAME` | (none) | Prompt para retrieval (solo `jina-v5-small`) |

---

## Guía de Ejemplos por Modelo

### Jina V2 ES

Modelo bilingüe español-inglés, 768 dimensiones, sin Matryoshka.

```bash
make run MODEL=jina-v2-es INPUT=data.csv OUTPUT=build/out.parquet
make run-batch MODEL=jina-v2-es INPUT=data.parquet
make run-batch MODEL=jina-v2-es INPUT=data.parquet DEVICE=cpu BATCH=32
```

### Granite 311M

768 dimensiones, Matryoshka 768→128, 200+ idiomas, 32K contexto.

```bash
make run-batch MODEL=granite-311m INPUT=data.parquet                      # 768d
make run-batch MODEL=granite-311m INPUT=data.parquet TRUNCATE_DIM=512     # 512d
make run-batch MODEL=granite-311m INPUT=data.parquet TRUNCATE_DIM=384     # 384d
make run-batch MODEL=granite-311m INPUT=data.parquet TRUNCATE_DIM=256     # 256d
make run-batch MODEL=granite-311m INPUT=data.parquet TRUNCATE_DIM=128     # 128d
```

### Granite 97M

Modelo compacto, 384 dimensiones fijas, máxima velocidad.

```bash
make run-batch MODEL=granite-97m INPUT=data.parquet
make run-batch MODEL=granite-97m INPUT=data.parquet DEVICE=cpu BATCH=8    # CPU
```

### Jina V5 Small

1024 dimensiones, Matryoshka 1024→32, task-specific, 119+ idiomas.

**Tareas disponibles:** `text-matching`, `retrieval`, `classification`, `clustering`

```bash
# Text matching (default)
make run-batch MODEL=jina-v5-small INPUT=data.parquet

# Retrieval para documentos
make run-batch MODEL=jina-v5-small INPUT=data.parquet TASK=retrieval PROMPT_NAME=document

# Retrieval para queries
make run-batch MODEL=jina-v5-small INPUT=data.parquet TASK=retrieval PROMPT_NAME=query

# Clasificación
make run-batch MODEL=jina-v5-small INPUT=data.parquet TASK=classification

# Con Matryoshka
make run-batch MODEL=jina-v5-small INPUT=data.parquet TRUNCATE_DIM=512
make run-batch MODEL=jina-v5-small INPUT=data.parquet TRUNCATE_DIM=256
make run-batch MODEL=jina-v5-small INPUT=data.parquet TRUNCATE_DIM=128
make run-batch MODEL=jina-v5-small INPUT=data.parquet TRUNCATE_DIM=64
make run-batch MODEL=jina-v5-small INPUT=data.parquet TRUNCATE_DIM=32
```

---

## Estructura de Salida (Batch Processing)

```
build/
└── nombre_archivo/
    ├── checkpoint.json         # Estado de procesamiento (incluye modelo, tarea, dims)
    ├── process.log             # Log detallado
    ├── lote_000001.parquet     # Lotes individuales
    ├── lote_000002.parquet
    ├── ...
    └── nombre_archivo_completo.parquet  # Consolidado final
```

---

## Recuperación de Errores

- Reintentos automáticos con backoff exponencial (2s → 32s)
- Checkpoint después de cada lote exitoso
- `make resume` para continuar desde el último lote completado

---

## Recomendación según Caso de Uso

| Caso | Modelo | Comando |
|------|--------|---------|
| Datos en español/inglés, sin GPU | `jina-v2-es` | `MODEL=jina-v2-es DEVICE=cpu` |
| Multilenguaje, máxima calidad | `granite-311m` | `MODEL=granite-311m` |
| Máxima velocidad, poca memoria | `granite-97m` | `MODEL=granite-97m` |
| Tareas especializadas, mejor calidad | `jina-v5-small` | `MODEL=jina-v5-small TASK=retrieval` |
| Almacenamiento mínimo | `jina-v5-small` + Matryoshka | `MODEL=jina-v5-small TRUNCATE_DIM=32` |
| Equipo sin GPU | `granite-97m` | `MODEL=granite-97m DEVICE=cpu BATCH=8` |

---

## Estructura del Proyecto

```
demo_embedding/
├── models/                     # Registry de modelos (modular, extensible)
│   ├── __init__.py
│   ├── base.py                 # ModelConfig + registry
│   ├── jina_v2_es.py
│   ├── granite_r2.py
│   └── jina_v5_small.py
├── scripts/
│   ├── embed.py                # Single-file embedder
│   ├── embed_batch.py          # Batch processing
│   ├── convert_to_parquet.py
│   └── requirements.txt
├── data/                       # Archivos de entrada
├── build/                      # Archivos de salida
├── Makefile
└── README.md
```
