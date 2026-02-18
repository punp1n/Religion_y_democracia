from __future__ import annotations

import pandas as pd
from pathlib import Path


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    df_integrado_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"
    ruralidad_path = (
        base_dir
        / "data"
        / "ruralidad"
        / "estimaciones-y-proyecciones-2002-2035-comuna-y-área-urbana-y-rural-base2017.xlsx"
    )

    df_integrado = pd.read_csv(df_integrado_path)

    if "Cantidad de Denuncias" in df_integrado.columns:
        df_integrado = df_integrado.rename(
            columns={"Cantidad de Denuncias": "cantidad_de_denuncias"}
        )

    for col in ["poblacion_2024", "ruralidad", "denuncias_100mil_hab"]:
        if col in df_integrado.columns:
            df_integrado = df_integrado.drop(columns=[col])

    df_integrado["codigo_comuna"] = pd.to_numeric(
        df_integrado["Código Comuna 2018"], errors="coerce"
    ).astype("Int64")

    df_rural = pd.read_excel(
        ruralidad_path,
        sheet_name="EEPP comuna área",
        usecols=["Comuna", "Area (1=Urbano 2=Rural)", "Poblacion 2024"],
        engine="openpyxl",
    )
    df_rural["Comuna"] = pd.to_numeric(df_rural["Comuna"], errors="coerce").astype("Int64")
    df_rural["Area (1=Urbano 2=Rural)"] = pd.to_numeric(
        df_rural["Area (1=Urbano 2=Rural)"], errors="coerce"
    ).astype("Int64")
    df_rural["Poblacion 2024"] = pd.to_numeric(
        df_rural["Poblacion 2024"], errors="coerce"
    ).fillna(0)

    poblacion = df_rural.groupby("Comuna", as_index=False)["Poblacion 2024"].sum()
    poblacion = poblacion.rename(columns={"Poblacion 2024": "poblacion_2024"})

    area_pivot = df_rural.pivot_table(
        index="Comuna",
        columns="Area (1=Urbano 2=Rural)",
        values="Poblacion 2024",
        aggfunc="sum",
        fill_value=0,
    )
    urban = (
        area_pivot[1]
        if 1 in area_pivot.columns
        else pd.Series(0, index=area_pivot.index)
    )
    rural = (
        area_pivot[2]
        if 2 in area_pivot.columns
        else pd.Series(0, index=area_pivot.index)
    )
    ruralidad = (rural > urban).astype(int).rename("ruralidad").reset_index()

    ruralidad_df = poblacion.merge(ruralidad, on="Comuna", how="left")
    ruralidad_df["codigo_comuna"] = pd.to_numeric(
        ruralidad_df["Comuna"], errors="coerce"
    ).astype("Int64")

    df_integrado = df_integrado.merge(
        ruralidad_df[["codigo_comuna", "poblacion_2024", "ruralidad"]],
        on="codigo_comuna",
        how="left",
    )

    if "cantidad_de_denuncias" in df_integrado.columns:
        df_integrado["denuncias_100mil_hab"] = (
            df_integrado["cantidad_de_denuncias"] / df_integrado["poblacion_2024"]
        ) * 100000
    else:
        df_integrado["denuncias_100mil_hab"] = pd.NA

    df_integrado.to_csv(df_integrado_path, index=False)

    base_codes = set(df_integrado["codigo_comuna"].dropna().astype(int).tolist())
    rural_codes = set(ruralidad_df["codigo_comuna"].dropna().astype(int).tolist())

    unmatched_rural = sorted(rural_codes - base_codes)
    unmatched_base = sorted(base_codes - rural_codes)

    if unmatched_rural:
        print("Codigos en ruralidad sin match en df_integrado:")
        for code in unmatched_rural:
            print(f"- {code}")
    else:
        print("Todos los codigos de ruralidad hicieron match con df_integrado.")

    if unmatched_base:
        print("Codigos en df_integrado sin match en ruralidad:")
        for code in unmatched_base:
            print(f"- {code}")
    else:
        print("Todos los codigos de df_integrado hicieron match con ruralidad.")


if __name__ == "__main__":
    main()
