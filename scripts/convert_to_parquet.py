#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd


def convert_csv_to_parquet(input_path: str, output_path: str) -> None:
    p = Path(input_path)
    if not p.exists():
        print(f"ERROR: Archivo no encontrado: {input_path}")
        sys.exit(1)

    if p.suffix != ".csv":
        print(f"ERROR: Formato no soportado: {p.suffix}. Solo se acepta .csv")
        sys.exit(1)

    print(f"Leyendo: {input_path}")
    df = pd.read_csv(input_path)
    print(f"Registros: {len(df)} | Columnas: {df.columns.tolist()}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Guardado: {out} ({len(df)} registros)")


def main():
    parser = argparse.ArgumentParser(
        description="Convierte CSV a Parquet",
        epilog="Ejemplo: python scripts/convert_to_parquet.py --input data/sample.csv --output data/sample.parquet",
    )
    parser.add_argument("--input", required=True, help="Ruta al archivo CSV")
    parser.add_argument("--output", required=True, help="Ruta de salida Parquet")
    args = parser.parse_args()

    convert_csv_to_parquet(args.input, args.output)


if __name__ == "__main__":
    main()
