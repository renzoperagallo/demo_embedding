import argparse
import sys
import time

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


def get_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            print("ERROR: CUDA solicitado pero no disponible. Usa --device cpu o --device auto")
            sys.exit(1)
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description="Genera embeddings con jina-embeddings-v2-base-es")
    parser.add_argument("--input", default="data/glosas_clasificadas_llm_gemini_base_1.xlsx", help="Ruta al Excel de entrada")
    parser.add_argument("--output", default="data/embeddings_output.parquet", help="Ruta de salida Parquet")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Dispositivo de cómputo")
    parser.add_argument("--batch-size", type=int, default=64, help="Tamaño de batch para inferencia")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Dispositivo: {device}")

    print(f"Leyendo datos desde {args.input}...")
    df = pd.read_excel(args.input, usecols=["id", "funciones"])
    df = df.dropna(subset=["funciones"]).reset_index(drop=True)
    print(f"Registros válidos: {len(df)}")

    texts = df["funciones"].astype(str).tolist()

    print("Cargando modelo jina-embeddings-v2-base-es...")
    model = SentenceTransformer("jinaai/jina-embeddings-v2-base-es", trust_remote_code=True)
    model = model.to(device)
    print(f"Modelo en: {model.device}")

    print(f"Generando embeddings (batch_size={args.batch_size})...")
    start = time.time()
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    elapsed = time.time() - start
    print(f"Embeddings generados en {elapsed:.1f}s ({len(texts)/elapsed:.0f} textos/seg)")

    df_out = pd.DataFrame({
        "id": df["id"].values,
        "embedding": [vec.tolist() for vec in embeddings],
    })

    df_out.to_parquet(args.output, index=False)
    print(f"Guardado en {args.output} ({len(df_out)} registros, dim={embeddings.shape[1]})")


if __name__ == "__main__":
    main()
