from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    df_integrado_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"
    religion_path = base_dir / "data" / "religion" / "P6_Religion-o-credo.xlsx"
    ppoo_path = base_dir / "data" / "pueblos_originarios" / "P2-Pueblos-indigenas.xlsx"

    df_integrado = pd.read_csv(df_integrado_path)
    df_integrado["codigo_comuna"] = pd.to_numeric(
        df_integrado["Código Comuna 2018"], errors="coerce"
    ).astype("Int64")

    religion_cols = [
        "Población de 15 años o más",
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
    religion_sex_cols = [
        "poblacion_15_mas_con_religion",
        "hombres_15_mas_con_religion",
        "mujeres_15_mas_con_religion",
    ]
    ppoo_cols = ["n_pob_ppoo", "porcentaje_pob_ppoo"]

    drop_cols = [col for col in religion_cols + religion_sex_cols + ppoo_cols if col in df_integrado.columns]
    if drop_cols:
        df_integrado = df_integrado.drop(columns=drop_cols)

    df_religion = pd.read_excel(
        religion_path,
        sheet_name=2,
        skiprows=3,
        usecols=["Código comuna"] + religion_cols,
        engine="openpyxl",
    )
    df_religion["codigo_comuna"] = pd.to_numeric(
        df_religion["Código comuna"], errors="coerce"
    ).astype("Int64")
    df_religion = df_religion[df_religion["codigo_comuna"].notna()]
    df_religion = df_religion[df_religion["codigo_comuna"] > 0]
    religion_by_comuna = df_religion.groupby("codigo_comuna", as_index=False)[
        religion_cols
    ].sum()

    df_religion_sex = pd.read_excel(
        religion_path,
        sheet_name=4,
        skiprows=3,
        usecols=[
            "Código comuna",
            "Población de 15 años o más que tiene una religión o credo",
            "Hombre",
            "Mujer",
        ],
        engine="openpyxl",
    )
    df_religion_sex["codigo_comuna"] = pd.to_numeric(
        df_religion_sex["Código comuna"], errors="coerce"
    ).astype("Int64")
    df_religion_sex = df_religion_sex[df_religion_sex["codigo_comuna"].notna()]
    df_religion_sex = df_religion_sex[df_religion_sex["codigo_comuna"] > 0]
    df_religion_sex = df_religion_sex.rename(
        columns={
            "Población de 15 años o más que tiene una religión o credo": "poblacion_15_mas_con_religion",
            "Hombre": "hombres_15_mas_con_religion",
            "Mujer": "mujeres_15_mas_con_religion",
        }
    )
    religion_sex_by_comuna = df_religion_sex.groupby(
        "codigo_comuna", as_index=False
    )[religion_sex_cols].sum()

    df_ppoo = pd.read_excel(
        ppoo_path,
        sheet_name=2,
        skiprows=3,
        usecols=[
            "Código comuna",
            "Población que es o se considera perteneciente a un pueblo indígena u originario",
        ],
        engine="openpyxl",
    )
    df_ppoo["codigo_comuna"] = pd.to_numeric(
        df_ppoo["Código comuna"], errors="coerce"
    ).astype("Int64")
    df_ppoo = df_ppoo[df_ppoo["codigo_comuna"].notna()]
    df_ppoo = df_ppoo[df_ppoo["codigo_comuna"] > 0]
    df_ppoo = df_ppoo.rename(
        columns={
            "Población que es o se considera perteneciente a un pueblo indígena u originario": "n_pob_ppoo"
        }
    )
    ppoo_by_comuna = df_ppoo.groupby("codigo_comuna", as_index=False)[
        "n_pob_ppoo"
    ].sum()

    df_integrado = df_integrado.merge(religion_by_comuna, on="codigo_comuna", how="left")
    df_integrado = df_integrado.merge(
        religion_sex_by_comuna, on="codigo_comuna", how="left"
    )
    df_integrado = df_integrado.merge(ppoo_by_comuna, on="codigo_comuna", how="left")

    if "poblacion_2024" in df_integrado.columns:
        df_integrado["porcentaje_pob_ppoo"] = (
            df_integrado["n_pob_ppoo"] / df_integrado["poblacion_2024"]
        )
    else:
        df_integrado["porcentaje_pob_ppoo"] = pd.NA

    df_integrado.to_csv(df_integrado_path, index=False)

    base_codes = set(df_integrado["codigo_comuna"].dropna().astype(int))
    religion_codes = set(religion_by_comuna["codigo_comuna"].dropna().astype(int))
    religion_sex_codes = set(
        religion_sex_by_comuna["codigo_comuna"].dropna().astype(int)
    )
    ppoo_codes = set(ppoo_by_comuna["codigo_comuna"].dropna().astype(int))

    unmatched_religion = sorted(religion_codes - base_codes)
    unmatched_religion_sex = sorted(religion_sex_codes - base_codes)
    unmatched_ppoo = sorted(ppoo_codes - base_codes)
    unmatched_base_religion = sorted(base_codes - religion_codes)
    unmatched_base_religion_sex = sorted(base_codes - religion_sex_codes)
    unmatched_base_ppoo = sorted(base_codes - ppoo_codes)

    if unmatched_religion:
        print("Codigos en religion (sheet 2) sin match en df_integrado:")
        for code in unmatched_religion:
            print(f"- {code}")
    else:
        print("Todos los codigos de religion (sheet 2) hicieron match con df_integrado.")

    if unmatched_base_religion:
        print("Codigos en df_integrado sin match en religion (sheet 2):")
        for code in unmatched_base_religion:
            print(f"- {code}")
    else:
        print("Todos los codigos de df_integrado hicieron match con religion (sheet 2).")

    if unmatched_religion_sex:
        print("Codigos en religion (sheet 4) sin match en df_integrado:")
        for code in unmatched_religion_sex:
            print(f"- {code}")
    else:
        print("Todos los codigos de religion (sheet 4) hicieron match con df_integrado.")

    if unmatched_base_religion_sex:
        print("Codigos en df_integrado sin match en religion (sheet 4):")
        for code in unmatched_base_religion_sex:
            print(f"- {code}")
    else:
        print("Todos los codigos de df_integrado hicieron match con religion (sheet 4).")

    if unmatched_ppoo:
        print("Codigos en pueblos originarios sin match en df_integrado:")
        for code in unmatched_ppoo:
            print(f"- {code}")
    else:
        print("Todos los codigos de pueblos originarios hicieron match con df_integrado.")

    if unmatched_base_ppoo:
        print("Codigos en df_integrado sin match en pueblos originarios:")
        for code in unmatched_base_ppoo:
            print(f"- {code}")
    else:
        print("Todos los codigos de df_integrado hicieron match con pueblos originarios.")


if __name__ == "__main__":
    main()
