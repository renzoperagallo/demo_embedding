#!/usr/bin/env python3
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from models import get_model_config, list_models

MODEL_CHOICES = list_models()


def get_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            print("ERROR: CUDA no disponible. Usa --device cpu o --device auto")
            sys.exit(1)
        return torch.device("cuda")
    return torch.device("cpu")


def validate_input(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        print(f"ERROR: Archivo no encontrado: {path}")
        sys.exit(1)

    if p.suffix == ".csv":
        df = pd.read_csv(path)
    elif p.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif p.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        print(f"ERROR: Formato no soportado: {p.suffix}. Usa .csv, .xlsx o .parquet")
        sys.exit(1)

    if "id" not in df.columns:
        print("ERROR: El archivo debe tener una columna 'id'")
        sys.exit(1)

    text_col = None
    for col in ["glosa", "funciones", "funcion", "texto", "text"]:
        if col in df.columns:
            text_col = col
            break

    if text_col is None:
        print("ERROR: Columna de texto no encontrada. Usa: glosa, funciones, funcion, texto o text")
        sys.exit(1)

    df = df.rename(columns={text_col: "glosa"})
    df = df.dropna(subset=["glosa"]).reset_index(drop=True)
    print(f"Archivo: {path} | Registros: {len(df)} | Columna texto: {text_col}")
    return df[["id", "glosa"]]


def validate_args_with_config(args, config):
    if args.task and not config.supports_task:
        print(f"ERROR: --task no es soportado por el modelo '{config.key}'. Los modelos que soportan tareas son: jina-v5-small")
        sys.exit(1)

    if args.task and config.valid_tasks and args.task not in config.valid_tasks:
        print(f"ERROR: Tarea '{args.task}' no válida. Válidas para {config.key}: {', '.join(config.valid_tasks)}")
        sys.exit(1)

    if args.prompt_name and not config.supports_prompt_name:
        print(f"ERROR: --prompt-name no es soportado por el modelo '{config.key}'")
        sys.exit(1)

    if args.prompt_name and args.task != "retrieval":
        print("ERROR: --prompt-name solo es válido con --task retrieval")
        sys.exit(1)

    if args.prompt_name and config.prompt_choices and args.prompt_name not in config.prompt_choices:
        print(f"ERROR: Prompt '{args.prompt_name}' no válido. Válidos: {', '.join(config.prompt_choices)}")
        sys.exit(1)

    if args.truncate_dim and not config.truncate_dims:
        print(f"ERROR: --truncate-dim no es soportado por el modelo '{config.key}' (no tiene Matryoshka)")
        sys.exit(1)

    if args.truncate_dim and args.truncate_dim not in config.truncate_dims:
        dims = ", ".join(str(d) for d in config.truncate_dims)
        print(f"ERROR: Dimensión de truncado '{args.truncate_dim}' no válida para {config.key}. Válidas: {dims}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Genera embeddings usando el modelo seleccionado",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Modelos disponibles:
  {chr(10).join(f'  {k}' for k in MODEL_CHOICES)}

Ejemplos:
  python scripts/embed.py --model jina-v2-es --input data.csv --output build/out.parquet
  python scripts/embed.py --model granite-311m --input data.csv --output build/out.parquet --truncate-dim 384
  python scripts/embed.py --model granite-97m --input data.csv --output build/out.parquet --device cpu
  python scripts/embed.py --model jina-v5-small --input data.csv --output build/out.parquet --task retrieval --prompt-name document
        """,
    )
    parser.add_argument("--model", required=True, choices=MODEL_CHOICES, help="Modelo a usar")
    parser.add_argument("--input", required=True, help="Ruta al archivo CSV/XLSX/Parquet de entrada")
    parser.add_argument("--output", required=True, help="Ruta de salida Parquet")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Dispositivo (default: auto)")
    parser.add_argument("--batch-size", type=int, default=64, help="Tamaño de batch (default: 64)")
    parser.add_argument("--task", type=str, default=None, help="Tarea de embedding (solo modelos que lo soportan: text-matching, retrieval, classification, clustering)")
    parser.add_argument("--prompt-name", type=str, default=None, help="Prompt para retrieval: query o document")
    parser.add_argument("--truncate-dim", type=int, default=None, help="Truncar embeddings a N dimensiones (Matryoshka)")
    args = parser.parse_args()

    config = get_model_config(args.model)

    validate_args_with_config(args, config)

    if args.task is None and config.supports_task:
        args.task = config.default_task

    output_dim = args.truncate_dim if args.truncate_dim else config.default_dim

    df = validate_input(args.input)
    device = get_device(args.device)
    print(f"Dispositivo: {device}")

    texts = df["glosa"].astype(str).tolist()

    task_label = ""
    if config.supports_task and args.task:
        task_label = f" | tarea: {args.task}"
        if args.task == "retrieval" and args.prompt_name:
            task_label += f" ({args.prompt_name})"

    dim_label = f" | dim: {output_dim}"
    if args.truncate_dim:
        dim_label += " (Matryoshka)"

    print(f"Cargando modelo: {config.key} ({config.model_id}){task_label}{dim_label}")

    model_kwargs = {}
    config_kwargs = {}

    if config.gpu_bfloat16 and device.type == "cuda":
        model_kwargs["dtype"] = torch.bfloat16

    if config.gpu_flash_attn and device.type == "cuda":
        try:
            import flash_attn
            config_kwargs["_attn_implementation"] = "flash_attention_2"
            print("flash-attention-2 habilitado")
        except ImportError:
            pass

    model = SentenceTransformer(
        config.model_id,
        trust_remote_code=config.trust_remote_code,
        device=device,
        model_kwargs=model_kwargs if model_kwargs else None,
        config_kwargs=config_kwargs if config_kwargs else None,
    )

    print(f"Generando embeddings (batch_size={args.batch_size})...")
    start = time.time()

    encode_kwargs = {
        "inputs": texts,
        "batch_size": args.batch_size,
        "show_progress_bar": True,
        "normalize_embeddings": True,
    }
    if config.supports_task and args.task:
        encode_kwargs["task"] = args.task
    if config.supports_task and args.prompt_name:
        encode_kwargs["prompt_name"] = args.prompt_name
    if args.truncate_dim:
        encode_kwargs["truncate_dim"] = args.truncate_dim

    embeddings = model.encode(**encode_kwargs)

    elapsed = time.time() - start
    print(f"Completado en {elapsed:.1f}s ({len(texts)/elapsed:.0f} txt/s)")

    df_out = pd.DataFrame({
        "id": df["id"].values,
        "embedding": [vec.tolist() for vec in embeddings],
    })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(out_path, index=False)
    print(f"Guardado: {out_path} ({len(df_out)} registros, dim={embeddings.shape[1]})")


if __name__ == "__main__":
    main()
