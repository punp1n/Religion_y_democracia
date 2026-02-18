from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


def clean_name(value: str) -> str:
    text = str(value).strip().lower()
    text = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    df_integrado_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"

    df = pd.read_csv(df_integrado_path)

    total_votacion_col = "tricel_2025_1v_total_votacion"
    if total_votacion_col not in df.columns:
        raise ValueError(f"No se encontró la columna {total_votacion_col}.")

    candidate_cols = [
        "FRANCO PARISI FERNANDEZ",
        "JEANNETTE JARA ROMAN",
        "MARCO ANTONIO ENRIQUEZ-OMINAMI GUMUCIO",
        "JOHANNES KAISER BARENTS-VON HOHENHAGEN",
        "JOSE ANTONIO KAST RIST",
        "EDUARDO ANTONIO ARTES BRICHETTI",
        "EVELYN MATTHEI FORNET",
        "HAROLD MAYNE-NICHOLLS SECUL",
    ]
    religion_cols = [
        "Católica",
        "Evangélica o protestante",
        "Judía",
        "Musulmana",
        "Iglesia de Jesucristo de los Santos de los Últimos Días",
        "Católica Ortodoxa",
        "Budista",
        "Hinduista",
        "Fe Bahá'í",
        "Testigo de Jehová",
        "Otros cristianos y tradiciones relacionadas con Cristo",
        "Otras religiones o credos",
        "Ninguna",
        "Religión o credo no declarado",
    ]

    derived_cols = ["tricel_2025_1v_votos_validos", "pob_ppoo_100mil"]
    derived_cols += [f"share_total_{clean_name(col)}" for col in candidate_cols]
    derived_cols += [f"share_validos_{clean_name(col)}" for col in candidate_cols]
    derived_cols += [f"share_religion_{clean_name(col)}" for col in religion_cols]

    drop_cols = [col for col in derived_cols if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    for col in candidate_cols + ["Nulos", "Blancos", total_votacion_col]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df[total_votacion_col] = pd.to_numeric(df[total_votacion_col], errors="coerce")
    df["tricel_2025_1v_votos_validos"] = (
        df[total_votacion_col] - df["Nulos"] - df["Blancos"]
    )

    for col in candidate_cols:
        share_total_col = f"share_total_{clean_name(col)}"
        share_valid_col = f"share_validos_{clean_name(col)}"
        df[share_total_col] = safe_divide(df[col], df[total_votacion_col])
        df[share_valid_col] = safe_divide(df[col], df["tricel_2025_1v_votos_validos"])

    df["Población de 15 años o más"] = pd.to_numeric(
        df["Población de 15 años o más"], errors="coerce"
    )
    for col in religion_cols:
        share_col = f"share_religion_{clean_name(col)}"
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[share_col] = safe_divide(df[col], df["Población de 15 años o más"])

    if "poblacion_2024" in df.columns and "n_pob_ppoo" in df.columns:
        df["pob_ppoo_100mil"] = (
            df["n_pob_ppoo"] / df["poblacion_2024"].replace(0, np.nan)
        ) * 100000
    else:
        df["pob_ppoo_100mil"] = pd.NA

    df.to_csv(df_integrado_path, index=False)


if __name__ == "__main__":
    main()
