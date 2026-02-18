from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    input_path = base_dir / "data" / "df_integrado" / "df_integrado_sin_missing.csv"
    if not input_path.exists():
        input_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"

    output_path = (
        base_dir / "data" / "df_integrado" / "df_integrado_sin_missing_ideologia.csv"
    )

    df = pd.read_csv(input_path)

    candidate_groups = {
        "izquierda": [
            "JEANNETTE JARA ROMAN",
            "MARCO ANTONIO ENRIQUEZ-OMINAMI GUMUCIO",
            "EDUARDO ANTONIO ARTES BRICHETTI",
        ],
        "centro": ["HAROLD MAYNE-NICHOLLS SECUL"],
        "derecha_tradicional": ["EVELYN MATTHEI FORNET"],
        "derecha_populista": ["FRANCO PARISI FERNANDEZ"],
        "derecha_extrema": [
            "JOHANNES KAISER BARENTS-VON HOHENHAGEN",
            "JOSE ANTONIO KAST RIST",
        ],
    }

    for col in {col for cols in candidate_groups.values() for col in cols}:
        if col not in df.columns:
            raise ValueError(f"No se encontro la columna de candidato: {col}.")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "tricel_2025_1v_votos_validos" not in df.columns:
        total_col = "tricel_2025_1v_total_votacion"
        if total_col not in df.columns:
            raise ValueError(
                "No se encontro la columna 'tricel_2025_1v_votos_validos' ni la total."
            )
        for col in ["Nulos", "Blancos", total_col]:
            if col not in df.columns:
                raise ValueError(f"No se encontro la columna necesaria: {col}.")
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["tricel_2025_1v_votos_validos"] = (
            df[total_col] - df["Nulos"] - df["Blancos"]
        )
    else:
        df["tricel_2025_1v_votos_validos"] = pd.to_numeric(
            df["tricel_2025_1v_votos_validos"], errors="coerce"
        )

    for ideologia, cols in candidate_groups.items():
        votos_col = f"votos_ideologia_{ideologia}"
        share_col = f"share_validos_ideologia_{ideologia}"
        df[votos_col] = df[cols].sum(axis=1)
        df[share_col] = safe_divide(df[votos_col], df["tricel_2025_1v_votos_validos"])

    derecha_total_cols = [
        "share_validos_ideologia_derecha_tradicional",
        "share_validos_ideologia_derecha_populista",
        "share_validos_ideologia_derecha_extrema",
    ]
    df["share_validos_ideologia_derecha_total"] = df[derecha_total_cols].sum(axis=1)

    df.to_csv(output_path, index=False)

    print("Archivo generado:", output_path)


if __name__ == "__main__":
    main()
