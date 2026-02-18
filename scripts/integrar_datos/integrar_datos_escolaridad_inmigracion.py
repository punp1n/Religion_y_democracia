from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    df_integrado_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"
    escolaridad_path = base_dir / "data" / "escolaridad" / "P7_Educacion.xlsx"
    inmigracion_path = (
        base_dir / "data" / "inmigracion" / "D4_Inmigracion-Internacional.xlsx"
    )

    df_integrado = pd.read_csv(df_integrado_path)
    df_integrado["codigo_comuna"] = pd.to_numeric(
        df_integrado["Código Comuna 2018"], errors="coerce"
    ).astype("Int64")

    drop_cols = [
        "anios_escolaridad_promedio_+18",
        "inmigrantes_internacionales",
        "inmigrantes_100mil_hab",
    ]
    df_integrado = df_integrado.drop(
        columns=[col for col in drop_cols if col in df_integrado.columns]
    )

    df_escolaridad = pd.read_excel(
        escolaridad_path,
        sheet_name="4",
        skiprows=3,
        usecols=[
            "Código comuna",
            "Sexo",
            "Años de escolaridad promedio para la población de 18 años o más",
        ],
        engine="openpyxl",
    )
    df_escolaridad = df_escolaridad[df_escolaridad["Sexo"] == "Total Comuna"].copy()
    df_escolaridad["codigo_comuna"] = pd.to_numeric(
        df_escolaridad["Código comuna"], errors="coerce"
    ).astype("Int64")
    df_escolaridad = df_escolaridad[df_escolaridad["codigo_comuna"].notna()]
    df_escolaridad = df_escolaridad[df_escolaridad["codigo_comuna"] > 0]
    df_escolaridad[
        "Años de escolaridad promedio para la población de 18 años o más"
    ] = pd.to_numeric(
        df_escolaridad[
            "Años de escolaridad promedio para la población de 18 años o más"
        ],
        errors="coerce",
    )
    escolaridad_by_comuna = (
        df_escolaridad.groupby("codigo_comuna", as_index=False)[
            "Años de escolaridad promedio para la población de 18 años o más"
        ]
        .mean()
        .rename(
            columns={
                "Años de escolaridad promedio para la población de 18 años o más": "anios_escolaridad_promedio_+18"
            }
        )
    )

    df_inmigracion = pd.read_excel(
        inmigracion_path,
        sheet_name="4",
        skiprows=3,
        usecols=[
            "Codigo comuna",
            "País o continente de nacimiento",
            "Inmigrantes internacionales",
        ],
        engine="openpyxl",
    )
    df_inmigracion = df_inmigracion[
        df_inmigracion["País o continente de nacimiento"]
        == "Total nacidos fuera del país"
    ].copy()
    df_inmigracion["codigo_comuna"] = pd.to_numeric(
        df_inmigracion["Codigo comuna"], errors="coerce"
    ).astype("Int64")
    df_inmigracion = df_inmigracion[df_inmigracion["codigo_comuna"].notna()]
    df_inmigracion = df_inmigracion[df_inmigracion["codigo_comuna"] > 0]
    df_inmigracion["Inmigrantes internacionales"] = pd.to_numeric(
        df_inmigracion["Inmigrantes internacionales"], errors="coerce"
    ).fillna(0)
    inmigracion_by_comuna = (
        df_inmigracion.groupby("codigo_comuna", as_index=False)[
            "Inmigrantes internacionales"
        ]
        .sum()
        .rename(
            columns={"Inmigrantes internacionales": "inmigrantes_internacionales"}
        )
    )

    df_integrado = df_integrado.merge(
        escolaridad_by_comuna, on="codigo_comuna", how="left"
    )
    df_integrado = df_integrado.merge(
        inmigracion_by_comuna, on="codigo_comuna", how="left"
    )

    if "poblacion_2024" in df_integrado.columns:
        df_integrado["inmigrantes_100mil_hab"] = (
            df_integrado["inmigrantes_internacionales"] / df_integrado["poblacion_2024"]
        ) * 100000
    else:
        df_integrado["inmigrantes_100mil_hab"] = pd.NA

    df_integrado.to_csv(df_integrado_path, index=False)

    base_codes = set(df_integrado["codigo_comuna"].dropna().astype(int))
    escolaridad_codes = set(
        escolaridad_by_comuna["codigo_comuna"].dropna().astype(int)
    )
    inmigracion_codes = set(
        inmigracion_by_comuna["codigo_comuna"].dropna().astype(int)
    )

    unmatched_escolaridad = sorted(escolaridad_codes - base_codes)
    unmatched_inmigracion = sorted(inmigracion_codes - base_codes)
    unmatched_base_escolaridad = sorted(base_codes - escolaridad_codes)
    unmatched_base_inmigracion = sorted(base_codes - inmigracion_codes)

    if unmatched_escolaridad:
        print("Codigos en escolaridad sin match en df_integrado:")
        for code in unmatched_escolaridad:
            print(f"- {code}")
    else:
        print("Todos los codigos de escolaridad hicieron match con df_integrado.")

    if unmatched_base_escolaridad:
        print("Codigos en df_integrado sin match en escolaridad:")
        for code in unmatched_base_escolaridad:
            print(f"- {code}")
    else:
        print("Todos los codigos de df_integrado hicieron match con escolaridad.")

    if unmatched_inmigracion:
        print("Codigos en inmigracion sin match en df_integrado:")
        for code in unmatched_inmigracion:
            print(f"- {code}")
    else:
        print("Todos los codigos de inmigracion hicieron match con df_integrado.")

    if unmatched_base_inmigracion:
        print("Codigos en df_integrado sin match en inmigracion:")
        for code in unmatched_base_inmigracion:
            print(f"- {code}")
    else:
        print("Todos los codigos de df_integrado hicieron match con inmigracion.")


if __name__ == "__main__":
    main()
