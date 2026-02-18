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


def ensure_shares(df: pd.DataFrame) -> pd.DataFrame:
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
    else:
        for col in [
            "JOSE ANTONIO KAST RIST",
            "JOHANNES KAISER BARENTS-VON HOHENHAGEN",
        ]:
            if col not in df.columns:
                raise ValueError(f"No se encontro la columna de candidato: {col}.")
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["share_validos_derecha_extrema"] = safe_divide(
            df["JOSE ANTONIO KAST RIST"] + df["JOHANNES KAISER BARENTS-VON HOHENHAGEN"],
            df["tricel_2025_1v_votos_validos"],
        )

    return df


def build_religiosity(df: pd.DataFrame) -> pd.DataFrame:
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

    return df


def correlation_matrix(df: pd.DataFrame, vars_list: list[str], method: str) -> pd.DataFrame:
    data = df[vars_list].copy()
    return data.corr(method=method)


def plot_scatter_with_trend(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sns.regplot(
        x=x_col,
        y=y_col,
        data=df,
        ax=ax,
        scatter_kws={"alpha": 0.6, "s": 18, "color": "#4C72B0"},
        line_kws={"color": "#1B4F72", "lw": 2},
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parents[3]
    df_path = base_dir / "data" / "df_integrado" / "df_integrado_sin_missing_ideologia.csv"
    if not df_path.exists():
        df_path = base_dir / "data" / "df_integrado" / "df_integrado_sin_missing.csv"
    if not df_path.exists():
        df_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"

    output_dir = base_dir / "Resultados" / "Descriptivos" / "Resultados"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(df_path)
    if "codigo_comuna" in df.columns:
        df = df[df["codigo_comuna"] != 12202].copy()

    df = ensure_shares(df)
    df = build_religiosity(df)

    candidate_shares = [
        "share_validos_franco_parisi_fernandez",
        "share_validos_jeannette_jara_roman",
        "share_validos_marco_antonio_enriquez_ominami_gumucio",
        "share_validos_johannes_kaiser_barents_von_hohenhagen",
        "share_validos_jose_antonio_kast_rist",
        "share_validos_eduardo_antonio_artes_brichetti",
        "share_validos_evelyn_matthei_fornet",
        "share_validos_harold_mayne_nicholls_secul",
    ]

    block_shares = [
        "share_validos_ideologia_izquierda",
        "share_validos_ideologia_centro",
        "share_validos_ideologia_derecha_tradicional",
        "share_validos_ideologia_derecha_populista",
        "share_validos_ideologia_derecha_extrema",
    ]

    religion_vars = [
        "share_religiosos_A",
        "share_religiosos_B",
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
        "share_religion_no_declarado",
    ]

    vars_corr = [
        col for col in (religion_vars + candidate_shares + block_shares) if col in df.columns
    ]

    for col in vars_corr:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    pearson = correlation_matrix(df, vars_corr, method="pearson")
    spearman = correlation_matrix(df, vars_corr, method="spearman")

    pearson.to_csv(output_dir / "04_tabla_correlaciones_pearson.csv")
    spearman.to_csv(output_dir / "04_tabla_correlaciones_spearman.csv")

    sns.set_theme(style="whitegrid", context="paper", font="DejaVu Serif")
    plt.rcParams["figure.dpi"] = 150

    scatter_specs = [
        (
            "share_religion_evangelica_o_protestante",
            "share_validos_kast",
            "% evangelica",
            "Share votos validos Kast",
            "04_scatter_evangelica_vs_kast.png",
        ),
        (
            "share_religion_evangelica_o_protestante",
            "share_validos_kaiser",
            "% evangelica",
            "Share votos validos Kaiser",
            "04_scatter_evangelica_vs_kaiser.png",
        ),
        (
            "share_religion_evangelica_o_protestante",
            "share_validos_derecha_extrema",
            "% evangelica",
            "Share votos validos derecha extrema",
            "04_scatter_evangelica_vs_derecha_extrema.png",
        ),
        (
            "share_religiosos_A",
            "share_validos_derecha_extrema",
            "Religiosidad A",
            "Share votos validos derecha extrema",
            "04_scatter_religiosidadA_vs_derecha_extrema.png",
        ),
        (
            "share_religion_ninguna",
            "share_validos_derecha_extrema",
            "% ninguna religion",
            "Share votos validos derecha extrema",
            "04_scatter_ninguna_vs_derecha_extrema.png",
        ),
    ]

    for x_col, y_col, x_label, y_label, filename in scatter_specs:
        if x_col not in df.columns or y_col not in df.columns:
            raise ValueError(
                f"No se encontraron columnas para scatter: {x_col}, {y_col}."
            )
        plot_scatter_with_trend(
            df,
            x_col=x_col,
            y_col=y_col,
            x_label=x_label,
            y_label=y_label,
            output_path=output_dir / filename,
        )

    print("Resultados del Paso 4 guardados en:", output_dir)


if __name__ == "__main__":
    main()
