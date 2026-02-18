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


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    df_integrado_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"
    denuncias_path = (
        base_dir
        / "data"
        / "denuncias"
        / "INE 2024 Base Casos delitos y faltas sin_1013.xlsx"
    )

    df_integrado = pd.read_csv(df_integrado_path)
    df_integrado["Nombre Comuna"] = df_integrado["Nombre Comuna"].map(
        apply_canonical_comuna
    )
    df_integrado["comuna_norm"] = df_integrado["Nombre Comuna"].map(normalize_comuna)
    base_norm = set(df_integrado["comuna_norm"].unique())

    df_denuncias = pd.read_excel(
        denuncias_path,
        usecols=["Comuna_de_ocurrencia", "Cantidad de Denuncias"],
        engine="openpyxl",
    )
    df_denuncias["comuna_norm"] = df_denuncias["Comuna_de_ocurrencia"].map(
        normalize_comuna
    )
    df_denuncias["Cantidad de Denuncias"] = pd.to_numeric(
        df_denuncias["Cantidad de Denuncias"], errors="coerce"
    ).fillna(0)

    denuncias_by_comuna = (
        df_denuncias.groupby("comuna_norm", as_index=False)["Cantidad de Denuncias"]
        .sum()
        .rename(columns={"Cantidad de Denuncias": "cantidad_de_denuncias"})
    )

    drop_cols = []
    for col in ["cantidad_de_denuncias", "Cantidad de Denuncias"]:
        if col in df_integrado.columns:
            drop_cols.append(col)
    if drop_cols:
        df_integrado = df_integrado.drop(columns=drop_cols)

    df_integrado = df_integrado.merge(denuncias_by_comuna, on="comuna_norm", how="left")
    df_integrado.to_csv(df_integrado_path, index=False)

    unmatched = (
        df_denuncias.loc[~df_denuncias["comuna_norm"].isin(base_norm), "Comuna_de_ocurrencia"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    if unmatched:
        print("Comunas de denuncias sin match:")
        for name in sorted(unmatched):
            print(f"- {name}")
    else:
        print("Todas las comunas de denuncias hicieron match con el df integrado.")


if __name__ == "__main__":
    main()
