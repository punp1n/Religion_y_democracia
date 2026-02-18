from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().upper()
    text = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


COMMUNE_ALIASES = {
    "CABO DE HORNOS EX NAVARINO": "CABO DE HORNOS",
    "LLAILLAY": "LLAY LLAY",
    "LLAYLLAY": "LLAY LLAY",
    "LLAY LLAY": "LLAY LLAY",
    "MARCHIHUE": "MARCHIGUE",
    "MARCHIGUE": "MARCHIGUE",
    "PAIGUANO": "PAIHUANO",
    "PAIHUANO": "PAIHUANO",
    "TREGUACO": "TREHUACO",
    "TREHUACO": "TREHUACO",
}

CANONICAL_COMUNA_NAMES = {
    "CABO DE HORNOS": "Cabo de Hornos",
    "LLAY LLAY": "Llay Llay",
    "MARCHIGUE": "Marchigue",
    "PAIHUANO": "Paihuano",
    "TREHUACO": "Trehuaco",
}


def normalize_comuna(value: object) -> str:
    normalized = normalize_text(value)
    return COMMUNE_ALIASES.get(normalized, normalized)


def apply_canonical_comuna(value: object) -> object:
    if pd.isna(value):
        return value
    canonical = CANONICAL_COMUNA_NAMES.get(normalize_comuna(value))
    return canonical if canonical else value


def clean_column_name(value: str) -> str:
    text = normalize_text(value)
    text = text.lower().replace(" ", "_")
    return re.sub(r"_+", "_", text)


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]

    cut_path = base_dir / "data" / "RPC" / "CUT_2018_v04.xls"
    tricel_path = (
        base_dir
        / "data"
        / "TRICEL"
        / "resultados_2025_1v"
        / "Resultados-definitivos-eleccion-Presidencial-2025.xlsx"
    )
    output_dir = base_dir / "data" / "df_integrado"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "df_integrado.csv"

    df_cut = pd.read_excel(cut_path)
    df_cut["Nombre Comuna"] = df_cut["Nombre Comuna"].map(apply_canonical_comuna)
    df_cut["comuna_norm"] = df_cut["Nombre Comuna"].map(normalize_comuna)

    df_tricel = pd.read_excel(tricel_path, sheet_name="Mesa a mesa")
    df_tricel["Comuna"] = df_tricel["Comuna"].map(apply_canonical_comuna)
    df_tricel["comuna_norm"] = df_tricel["Comuna"].map(normalize_comuna)

    metadata_cols = {
        "Número Región",
        "Región",
        "Número Provincia",
        "Provincia",
        "Número Comuna",
        "Comuna",
        "Número Distrito",
        "Número Distrito.1",
        "Número Circunscripción Electoral",
        "Circunscripción Electoral",
        "Mesa",
        "Local",
        "Dirección del local",
        "comuna_norm",
    }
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
    total_cols = ["Nulos", "Blancos", "Total votación", "Inscritos"]
    value_cols = [col for col in candidate_cols + total_cols if col in df_tricel.columns]
    df_tricel[value_cols] = df_tricel[value_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    tricel_by_comuna = df_tricel.groupby("comuna_norm", as_index=False)[value_cols].sum()
    tricel_by_comuna["turnout"] = (
        tricel_by_comuna["Total votación"] / tricel_by_comuna["Inscritos"]
    ).replace([pd.NA, pd.NaT, float("inf")], 0)

    keep_names = set(candidate_cols + ["Nulos", "Blancos"])
    rename_map = {}
    for col in tricel_by_comuna.columns:
        if col == "comuna_norm":
            continue
        if col in keep_names:
            rename_map[col] = col
        else:
            rename_map[col] = f"tricel_2025_1v_{clean_column_name(col)}"
    tricel_by_comuna = tricel_by_comuna.rename(columns=rename_map)

    df_integrado = df_cut.merge(tricel_by_comuna, on="comuna_norm", how="left")

    df_integrado.to_csv(output_path, index=False)

    cut_norm = set(df_cut["comuna_norm"].unique())
    tricel_norm = set(df_tricel["comuna_norm"].unique())

    tricel_unmatched = (
        df_tricel.loc[~df_tricel["comuna_norm"].isin(cut_norm), "Comuna"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )
    cut_unmatched = (
        df_cut.loc[~df_cut["comuna_norm"].isin(tricel_norm), "Nombre Comuna"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    if tricel_unmatched:
        print("Comunas TRICEL sin match:")
        for name in sorted(tricel_unmatched):
            print(f"- {name}")
    else:
        print("Todas las comunas de TRICEL hicieron match con CUT.")

    if cut_unmatched:
        print("Comunas CUT sin match:")
        for name in sorted(cut_unmatched):
            print(f"- {name}")
    else:
        print("Todas las comunas de CUT hicieron match con TRICEL.")


if __name__ == "__main__":
    main()
