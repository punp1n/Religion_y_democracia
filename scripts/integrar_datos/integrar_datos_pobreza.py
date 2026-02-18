from __future__ import annotations

from pathlib import Path

import pandas as pd


def parse_lat_number(value: object) -> float | pd.NA:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("%", "").replace(" ", "")
    if not text:
        return pd.NA
    if "," in text:
        text = text.replace(".", "")
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return pd.NA


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    df_integrado_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"
    pobreza_path = (
        base_dir
        / "data"
        / "pobreza"
        / "Estimaciones_Indice_Pobreza_Multidimensional_Comunas_2022.xlsx"
    )

    df_integrado = pd.read_csv(df_integrado_path)
    df_integrado["codigo_comuna"] = pd.to_numeric(
        df_integrado["Código Comuna 2018"], errors="coerce"
    ).astype("Int64")

    drop_cols = [
        "n_pobreza_multidimensional_2022",
        "porcentaje_pobreza_multidimensional_2022",
    ]
    df_integrado = df_integrado.drop(
        columns=[col for col in drop_cols if col in df_integrado.columns]
    )

    df_pobreza = pd.read_excel(
        pobreza_path,
        sheet_name="Estimaciones",
        header=2,
        usecols=[
            "Código",
            "Número de personas en situación de pobreza multidimensional (**)",
            "Porcentaje de personas en situación de pobreza multidimensional 2022",
        ],
        engine="openpyxl",
    )
    df_pobreza["codigo_comuna"] = pd.to_numeric(
        df_pobreza["Código"], errors="coerce"
    ).astype("Int64")
    df_pobreza = df_pobreza[df_pobreza["codigo_comuna"].notna()]
    df_pobreza = df_pobreza[df_pobreza["codigo_comuna"] > 0]

    df_pobreza["n_pobreza_multidimensional_2022"] = df_pobreza[
        "Número de personas en situación de pobreza multidimensional (**)"
    ].map(parse_lat_number)
    df_pobreza["porcentaje_pobreza_multidimensional_2022"] = df_pobreza[
        "Porcentaje de personas en situación de pobreza multidimensional 2022"
    ].map(parse_lat_number)

    pobreza_by_comuna = (
        df_pobreza.groupby("codigo_comuna", as_index=False)[
            [
                "n_pobreza_multidimensional_2022",
                "porcentaje_pobreza_multidimensional_2022",
            ]
        ]
        .mean()
    )

    df_integrado = df_integrado.merge(
        pobreza_by_comuna, on="codigo_comuna", how="left"
    )
    df_integrado.to_csv(df_integrado_path, index=False)

    base_codes = set(df_integrado["codigo_comuna"].dropna().astype(int))
    pobreza_codes = set(pobreza_by_comuna["codigo_comuna"].dropna().astype(int))

    unmatched_pobreza = sorted(pobreza_codes - base_codes)
    unmatched_base = sorted(base_codes - pobreza_codes)

    if unmatched_pobreza:
        print("Codigos en pobreza sin match en df_integrado:")
        for code in unmatched_pobreza:
            print(f"- {code}")
    else:
        print("Todos los codigos de pobreza hicieron match con df_integrado.")

    if unmatched_base:
        print("Codigos en df_integrado sin match en pobreza:")
        for code in unmatched_base:
            print(f"- {code}")
    else:
        print("Todos los codigos de df_integrado hicieron match con pobreza.")


if __name__ == "__main__":
    main()
