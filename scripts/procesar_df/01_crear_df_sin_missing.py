from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    input_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"
    output_path = base_dir / "data" / "df_integrado" / "df_integrado_sin_missing.csv"

    df = pd.read_csv(input_path)

    if "codigo_comuna" not in df.columns:
        raise ValueError("No se encontro la columna 'codigo_comuna' para filtrar la comuna 12202.")

    df_clean = df[df["codigo_comuna"] != 12202].copy()

    df_clean.to_csv(output_path, index=False)

    print(
        "Archivo generado:",
        output_path,
        "| filas originales:",
        len(df),
        "| filas limpias:",
        len(df_clean),
    )


if __name__ == "__main__":
    main()
