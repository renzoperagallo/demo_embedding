#!/usr/bin/env python3
import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import psutil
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


def get_memory_usage() -> str:
    process = psutil.Process()
    mem_mb = process.memory_info().rss / 1024 / 1024
    return f"{mem_mb:.0f}MB"


def setup_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("embed_batch")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def load_or_create_checkpoint(
    output_dir: Path,
    input_file: str,
    total_rows: int,
    lot_size: int,
    inference_batch_size: int,
    max_retries: int,
    model_key: str,
    model_id: str,
    task: Optional[str],
    prompt_name: Optional[str],
    truncate_dim: Optional[int],
    output_dim: int,
) -> dict:
    checkpoint_path = output_dir / "checkpoint.json"

    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)
        return checkpoint

    total_lots = (total_rows + lot_size - 1) // lot_size
    now = datetime.now().isoformat()

    checkpoint = {
        "input_file": input_file,
        "output_dir": str(output_dir),
        "total_rows": total_rows,
        "lot_size": lot_size,
        "inference_batch_size": inference_batch_size,
        "max_retries": max_retries,
        "last_completed_lot": 0,
        "total_lots": total_lots,
        "status": "in_progress",
        "started_at": now,
        "last_updated": now,
        "processed_rows": 0,
        "model_key": model_key,
        "model_id": model_id,
        "task": task,
        "prompt_name": prompt_name,
        "truncate_dim": truncate_dim,
        "output_dim": output_dim,
        "errors": [],
    }

    save_checkpoint(checkpoint, output_dir)
    return checkpoint


def save_checkpoint(checkpoint: dict, output_dir: Path) -> None:
    checkpoint["last_updated"] = datetime.now().isoformat()
    checkpoint_path = output_dir / "checkpoint.json"
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, ensure_ascii=False)


def validate_input(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        print(f"ERROR: Archivo no encontrado: {path}")
        sys.exit(1)

    if p.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif p.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        print(f"ERROR: Formato no soportado: {p.suffix}. Usa .parquet o .csv")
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
        print(f"ERROR: --task no es soportado por el modelo '{config.key}'. Solo jina-v5-small soporta tareas")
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


def process_lot(
    df_lot: pd.DataFrame,
    model: SentenceTransformer,
    device: torch.device,
    inference_batch_size: int,
    config,
    task: Optional[str],
    prompt_name: Optional[str],
    truncate_dim: Optional[int],
) -> pd.DataFrame:
    texts = df_lot["glosa"].astype(str).tolist()

    encode_kwargs = {
        "inputs": texts,
        "batch_size": inference_batch_size,
        "show_progress_bar": False,
        "normalize_embeddings": True,
    }
    if config.supports_task and task:
        encode_kwargs["task"] = task
    if config.supports_task and prompt_name:
        encode_kwargs["prompt_name"] = prompt_name
    if truncate_dim:
        encode_kwargs["truncate_dim"] = truncate_dim

    embeddings = model.encode(**encode_kwargs)

    df_out = pd.DataFrame({
        "id": df_lot["id"].values,
        "embedding": [vec.tolist() for vec in embeddings],
    })

    return df_out


def consolidate_lots(output_dir: Path, total_lots: int, input_name: str) -> Path:
    dfs = []
    for i in range(1, total_lots + 1):
        lot_path = output_dir / f"lote_{i:06d}.parquet"
        if lot_path.exists():
            dfs.append(pd.read_parquet(lot_path))

    if not dfs:
        print("ERROR: No se encontraron lotes para consolidar")
        sys.exit(1)

    df_final = pd.concat(dfs, ignore_index=True)
    final_path = output_dir / f"{input_name}_completo.parquet"
    df_final.to_parquet(final_path, index=False)
    return final_path


def main():
    parser = argparse.ArgumentParser(
        description="Genera embeddings por lotes usando el modelo seleccionado",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Modelos disponibles:
  {chr(10).join(f'  {k}' for k in MODEL_CHOICES)}

Ejemplos:
  python scripts/embed_batch.py --model jina-v2-es --input data.parquet
  python scripts/embed_batch.py --model granite-311m --input data.parquet --truncate-dim 384
  python scripts/embed_batch.py --model granite-97m --input data.parquet --device cpu
  python scripts/embed_batch.py --model jina-v5-small --input data.parquet --task retrieval --prompt-name document
  python scripts/embed_batch.py --model jina-v5-small --input data.parquet --resume
        """,
    )
    parser.add_argument("--model", required=True, choices=MODEL_CHOICES, help="Modelo a usar")
    parser.add_argument("--input", required=True, help="Ruta al archivo Parquet/CSV de entrada")
    parser.add_argument("--lot-size", type=int, default=1000, help="Filas por lote (default: 1000)")
    parser.add_argument("--inference-batch", type=int, default=64, help="Batch size para inferencia (default: 64)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Dispositivo (default: auto)")
    parser.add_argument("--max-retries", type=int, default=5, help="Reintentos por lote (default: 5)")
    parser.add_argument("--resume", action="store_true", help="Reanudar desde checkpoint existente")
    parser.add_argument("--output-dir", default="build", help="Directorio base de salida (default: build)")
    parser.add_argument("--task", type=str, default=None, help="Tarea de embedding (solo modelos que lo soportan)")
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

    input_path = Path(args.input)
    input_name = input_path.stem
    output_dir = Path(args.output_dir) / input_name
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "process.log"
    logger = setup_logging(log_path)

    checkpoint = load_or_create_checkpoint(
        output_dir=output_dir,
        input_file=args.input,
        total_rows=len(df),
        lot_size=args.lot_size,
        inference_batch_size=args.inference_batch,
        max_retries=args.max_retries,
        model_key=config.key,
        model_id=config.model_id,
        task=args.task,
        prompt_name=args.prompt_name,
        truncate_dim=args.truncate_dim,
        output_dim=output_dim,
    )

    start_lot = 1
    if args.resume and checkpoint["status"] == "in_progress":
        start_lot = checkpoint["last_completed_lot"] + 1
        logger.info(f"REANUDANDO desde lote {start_lot}/{checkpoint['total_lots']}")
    elif args.resume and checkpoint["status"] == "completed":
        logger.info("Este archivo ya fue procesado completamente")
        sys.exit(0)

    task_desc = ""
    if config.supports_task and args.task:
        task_desc = f" | Tarea: {args.task}"
        if args.task == "retrieval" and args.prompt_name:
            task_desc += f" ({args.prompt_name})"

    logger.info(
        f"INICIO - Archivo: {args.input} | "
        f"Total: {len(df):,} filas | "
        f"Lotes: {checkpoint['total_lots']} | "
        f"Batch: {args.lot_size} | "
        f"Modelo: {config.key} ({config.model_id}){task_desc} | "
        f"Dim salida: {output_dim} | "
        f"Dispositivo: {device}"
    )

    print(f"Cargando modelo: {config.key} ({config.model_id}){task_desc}")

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

    total_start = time.time()

    for lot_num in range(start_lot, checkpoint["total_lots"] + 1):
        offset = (lot_num - 1) * args.lot_size
        end = min(offset + args.lot_size, len(df))
        df_lot = df.iloc[offset:end]

        success = False
        for attempt in range(1, args.max_retries + 1):
            try:
                lot_start = time.time()
                df_embed = process_lot(
                    df_lot, model, device, args.inference_batch,
                    config, args.task, args.prompt_name, args.truncate_dim,
                )
                lot_time = time.time() - lot_start

                lot_path = output_dir / f"lote_{lot_num:06d}.parquet"
                df_embed.to_parquet(lot_path, index=False)

                checkpoint["last_completed_lot"] = lot_num
                checkpoint["processed_rows"] = end
                save_checkpoint(checkpoint, output_dir)

                logger.info(
                    f"LOTE {lot_num}/{checkpoint['total_lots']} - "
                    f"Filas: {offset + 1}-{end} | "
                    f"Tiempo: {lot_time:.1f}s | "
                    f"Memoria: {get_memory_usage()} | "
                    f"Estado: OK"
                )

                success = True
                break

            except Exception as e:
                error_msg = f"LOTE {lot_num} INTENTO {attempt}/{args.max_retries} - ERROR: {type(e).__name__}: {str(e)}"
                logger.warning(error_msg)

                checkpoint["errors"].append({
                    "lot": lot_num,
                    "attempt": attempt,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                })
                save_checkpoint(checkpoint, output_dir)

                if attempt < args.max_retries:
                    wait_time = 2 ** attempt
                    logger.info(f"Reintentando en {wait_time}s...")
                    time.sleep(wait_time)

        if not success:
            checkpoint["status"] = "failed"
            save_checkpoint(checkpoint, output_dir)
            logger.error(
                f"ERROR FATAL - Lote {lot_num} fallo despues de {args.max_retries} intentos. "
                f"Procesados: {checkpoint['processed_rows']}/{checkpoint['total_rows']} filas. "
                f"Use --resume para reanudar."
            )
            sys.exit(1)

    total_time = time.time() - total_start

    logger.info("Consolidando lotes en archivo final...")
    final_path = consolidate_lots(output_dir, checkpoint["total_lots"], input_name)

    checkpoint["status"] = "completed"
    save_checkpoint(checkpoint, output_dir)

    logger.info(
        f"FIN - {checkpoint['total_lots']}/{checkpoint['total_lots']} lotes | "
        f"{len(df):,} filas | "
        f"Tiempo total: {total_time:.1f}s | "
        f"Archivo final: {final_path}"
    )

    print(f"\nCompletado: {final_path}")


if __name__ == "__main__":
    main()
