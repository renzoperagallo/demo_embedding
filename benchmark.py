import argparse
import gc
import time

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


def get_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA no disponible")
        return torch.device("cuda")
    return torch.device("cpu")


def benchmark(model, texts, device, batch_sizes, n_runs=3):
    results = []
    for bs in batch_sizes:
        times = []
        for _ in range(n_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model.encode(texts, batch_size=bs, show_progress_bar=False, normalize_embeddings=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        avg = sum(times) / len(times)
        std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5
        results.append({
            "device": str(device),
            "n_texts": len(texts),
            "batch_size": bs,
            "avg_time_s": round(avg, 3),
            "std_time_s": round(std, 3),
            "min_time_s": round(min(times), 3),
            "max_time_s": round(max(times), 3),
            "texts_per_sec": round(len(texts) / avg, 1),
            "avg_time_per_text_ms": round(avg / len(texts) * 1000, 2),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cpu-subset", type=int, default=500, help="Textos para benchmark CPU")
    parser.add_argument("--output", default="benchmark_results.csv")
    args = parser.parse_args()

    df = pd.read_excel("data/glosas_clasificadas_llm_gemini_base_1.xlsx", usecols=["id", "funciones"])
    df = df.dropna(subset=["funciones"]).reset_index(drop=True)
    texts = df["funciones"].astype(str).tolist()
    print(f"Registros totales: {len(texts)}")

    batch_sizes_gpu = [8, 16, 32, 64, 128]
    batch_sizes_cpu = [8, 16, 32]
    all_results = []

    # --- GPU ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n=== Benchmark GPU ({device}) ===")
        model = SentenceTransformer("jinaai/jina-embeddings-v2-base-es", trust_remote_code=True)
        model = model.to(device)

        model.encode(texts[:8], batch_size=8, show_progress_bar=False)
        torch.cuda.synchronize()

        results = benchmark(model, texts, device, batch_sizes_gpu, n_runs=args.runs)
        all_results.extend(results)

        for r in results:
            print(f"  bs={r['batch_size']:>3}  avg={r['avg_time_s']:.3f}s  "
                  f"throughput={r['texts_per_sec']:.0f} txt/s  "
                  f"per_text={r['avg_time_per_text_ms']:.2f}ms")

        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("GPU no disponible, saltando benchmark GPU")

    # --- CPU (subset) ---
    device = torch.device("cpu")
    cpu_texts = texts[:args.cpu_subset]
    print(f"\n=== Benchmark CPU ({device}, {len(cpu_texts)} textos) ===")
    model = SentenceTransformer("jinaai/jina-embeddings-v2-base-es", trust_remote_code=True)
    model = model.to(device)

    model.encode(cpu_texts[:8], batch_size=8, show_progress_bar=False)

    results = benchmark(model, cpu_texts, device, batch_sizes_cpu, n_runs=args.runs)
    # Escalar a dataset completo
    for r in results:
        r["texts_per_sec_full_dataset_estimate"] = round(r["texts_per_sec"], 1)
        r["estimated_full_dataset_time_s"] = round(len(texts) / r["texts_per_sec"], 1)
    all_results.extend(results)

    for r in results:
        print(f"  bs={r['batch_size']:>3}  avg={r['avg_time_s']:.3f}s  "
              f"throughput={r['texts_per_sec']:.0f} txt/s  "
              f"per_text={r['avg_time_per_text_ms']:.2f}ms  "
              f"est_full={r['estimated_full_dataset_time_s']:.0f}s")

    del model
    gc.collect()

    out_df = pd.DataFrame(all_results)
    out_df.to_csv(args.output, index=False)
    print(f"\nResultados guardados en {args.output}")


if __name__ == "__main__":
    main()
