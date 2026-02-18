from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def ensure_ideology_shares(df: pd.DataFrame) -> pd.DataFrame:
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

    if "tricel_2025_1v_votos_validos" not in df.columns:
        total_col = "tricel_2025_1v_total_votacion"
        for col in ["Nulos", "Blancos", total_col]:
            if col not in df.columns:
                raise ValueError(f"No se encontro la columna necesaria: {col}.")
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["tricel_2025_1v_votos_validos"] = (
            df[total_col] - df["Nulos"] - df["Blancos"]
        )

    df["tricel_2025_1v_votos_validos"] = pd.to_numeric(
        df["tricel_2025_1v_votos_validos"], errors="coerce"
    )

    for ideologia, cols in candidate_groups.items():
        votos_col = f"votos_ideologia_{ideologia}"
        share_col = f"share_validos_ideologia_{ideologia}"
        if votos_col not in df.columns:
            for col in cols:
                if col not in df.columns:
                    raise ValueError(f"No se encontro la columna de candidato: {col}.")
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df[votos_col] = df[cols].sum(axis=1)
        if share_col not in df.columns:
            df[share_col] = safe_divide(df[votos_col], df["tricel_2025_1v_votos_validos"])

    return df


def main() -> None:
    base_dir = Path(__file__).resolve().parents[3]
    input_path = base_dir / "data" / "df_integrado" / "df_integrado_sin_missing_ideologia.csv"
    if not input_path.exists():
        input_path = base_dir / "data" / "df_integrado" / "df_integrado_sin_missing.csv"
    if not input_path.exists():
        input_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"

    output_dir = base_dir / "Resultados" / "Descriptivos" / "Resultados"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    if "codigo_comuna" in df.columns:
        df = df[df["codigo_comuna"] != 12202].copy()

    df = ensure_ideology_shares(df)

    # Alias para consistencia con el plan del paper.
    if "share_validos_jose_antonio_kast_rist" in df.columns:
        df["share_validos_kast"] = pd.to_numeric(
            df["share_validos_jose_antonio_kast_rist"], errors="coerce"
        )
    if "share_validos_johannes_kaiser_barents_von_hohenhagen" in df.columns:
        df["share_validos_kaiser"] = pd.to_numeric(
            df["share_validos_johannes_kaiser_barents_von_hohenhagen"], errors="coerce"
        )
    if "share_validos_ideologia_derecha_extrema" in df.columns:
        df["share_validos_derecha_extrema"] = pd.to_numeric(
            df["share_validos_ideologia_derecha_extrema"], errors="coerce"
        )

    # Religiosidad total (A y B) y no declarado separado.
    if "Población de 15 años o más" in df.columns:
        df["Población de 15 años o más"] = pd.to_numeric(
            df["Población de 15 años o más"], errors="coerce"
        )
    if "poblacion_15_mas_con_religion" in df.columns:
        df["poblacion_15_mas_con_religion"] = pd.to_numeric(
            df["poblacion_15_mas_con_religion"], errors="coerce"
        )

    if (
        "poblacion_15_mas_con_religion" in df.columns
        and "Población de 15 años o más" in df.columns
    ):
        df["share_religiosos_A"] = safe_divide(
            df["poblacion_15_mas_con_religion"], df["Población de 15 años o más"]
        )

    if "share_religion_ninguna" in df.columns:
        df["share_religion_ninguna"] = pd.to_numeric(
            df["share_religion_ninguna"], errors="coerce"
        )
    if "share_religion_religion_o_credo_no_declarado" in df.columns:
        df["share_religion_religion_o_credo_no_declarado"] = pd.to_numeric(
            df["share_religion_religion_o_credo_no_declarado"], errors="coerce"
        )
        df["share_religion_no_declarado"] = df[
            "share_religion_religion_o_credo_no_declarado"
        ]

    if "share_religion_ninguna" in df.columns and "share_religion_no_declarado" in df.columns:
        df["share_religiosos_B"] = (
            1 - df["share_religion_ninguna"].fillna(0) - df["share_religion_no_declarado"].fillna(0)
        ).clip(lower=0, upper=1)

    outcome_candidates = [
        "share_validos_franco_parisi_fernandez",
        "share_validos_jeannette_jara_roman",
        "share_validos_marco_antonio_enriquez_ominami_gumucio",
        "share_validos_johannes_kaiser_barents_von_hohenhagen",
        "share_validos_jose_antonio_kast_rist",
        "share_validos_eduardo_antonio_artes_brichetti",
        "share_validos_evelyn_matthei_fornet",
        "share_validos_harold_mayne_nicholls_secul",
    ]
    outcome_blocks = [
        "share_validos_ideologia_izquierda",
        "share_validos_ideologia_centro",
        "share_validos_ideologia_derecha_tradicional",
        "share_validos_ideologia_derecha_populista",
        "share_validos_ideologia_derecha_extrema",
    ]

    religion_cols = [
        "share_religiosos_A",
        "share_religiosos_B",
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
        "share_religion_no_declarado",
    ]

    control_cols = [
        "anios_escolaridad_promedio_+18",
        "porcentaje_pobreza_multidimensional_2022",
        "ruralidad",
        "inmigrantes_100mil_hab",
        "porcentaje_pob_ppoo",
        "denuncias_100mil_hab",
        "tricel_2025_1v_turnout",
    ]

    all_cols = [
        col
        for col in (outcome_candidates + outcome_blocks + religion_cols + control_cols)
        if col in df.columns
    ]

    for col in all_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    desc = df[all_cols].agg(["count", "mean", "median", "std", "min", "max"]).T
    desc = desc.rename(
        columns={
            "count": "n",
            "mean": "media",
            "median": "mediana",
            "std": "sd",
            "min": "min",
            "max": "max",
        }
    )
    desc.to_csv(output_dir / "02_tabla_descriptivos_datos.csv")

    # Histograms (Paso 2)
    sns.set_theme(style="whitegrid", context="paper", font="DejaVu Serif")
    plt.rcParams["figure.dpi"] = 150

    hist_specs = [
        ("share_validos_kast", "02_hist_share_validos_kast.png"),
        ("share_validos_kaiser", "02_hist_share_validos_kaiser.png"),
        ("share_validos_derecha_extrema", "02_hist_share_validos_derecha_extrema.png"),
        (
            "share_religion_evangelica_o_protestante",
            "02_hist_share_religion_evangelica_o_protestante.png",
        ),
    ]

    for col, filename in hist_specs:
        if col not in df.columns:
            raise ValueError(f"No se encontro la columna requerida para histograma: {col}.")
        series = df[col].dropna()
        plt.figure(figsize=(7, 4.5))
        sns.histplot(series, bins=20, color="#4C72B0", edgecolor="white")
        plt.title(col)
        plt.xlabel("Share")
        plt.ylabel("Frecuencia")
        plt.tight_layout()
        plt.savefig(output_dir / filename)
        plt.close()

    print("Archivos del Paso 2 guardados en:", output_dir)


if __name__ == "__main__":
    main()
