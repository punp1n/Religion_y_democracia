from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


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


def prepare_variables(df: pd.DataFrame) -> pd.DataFrame:
    if "share_religion_religion_o_credo_no_declarado" in df.columns:
        df["share_religion_no_declarado"] = pd.to_numeric(
            df["share_religion_religion_o_credo_no_declarado"], errors="coerce"
        )

    numeric_cols = [
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
        "share_religion_no_declarado",
        "anios_escolaridad_promedio_+18",
        "porcentaje_pobreza_multidimensional_2022",
        "ruralidad",
        "inmigrantes_100mil_hab",
        "porcentaje_pob_ppoo",
        "denuncias_100mil_hab",
        "tricel_2025_1v_turnout",
        "tricel_2025_1v_votos_validos",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def fit_glm(
    data: pd.DataFrame, outcome: str, predictors: list[str], weight_col: str
) -> sm.GLM:
    model_data = data[[outcome] + predictors + [weight_col]].dropna().copy()
    if model_data.empty:
        raise ValueError(f"Sin datos para el outcome {outcome} con los predictores indicados.")

    y = model_data[outcome]
    X = sm.add_constant(model_data[predictors], has_constant="add")
    weights = model_data[weight_col]

    model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=weights)
    result = model.fit()
    try:
        result = result.get_robustcov_results(cov_type="HC1")
    except Exception:
        result = model.fit(cov_type="HC1")

    return result


def extract_results(result: sm.GLM, outcome: str, model_name: str) -> pd.DataFrame:
    conf_int = result.conf_int()
    rows = []
    for term in result.params.index:
        rows.append(
            {
                "outcome": outcome,
                "modelo": model_name,
                "termino": term,
                "coef": result.params[term],
                "se": result.bse[term],
                "z": result.tvalues[term],
                "p": result.pvalues[term],
                "ci_low": conf_int.loc[term, 0],
                "ci_high": conf_int.loc[term, 1],
                "n": int(result.nobs),
            }
        )
    return pd.DataFrame(rows)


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

    df = ensure_ideology_shares(df)
    df = prepare_variables(df)

    outcomes = {
        "share_validos_jose_antonio_kast_rist": "kast",
        "share_validos_johannes_kaiser_barents_von_hohenhagen": "kaiser",
        "share_validos_ideologia_izquierda": "izquierda",
        "share_validos_jeannette_jara_roman": "jeannette_jara",
        "share_validos_ideologia_derecha_tradicional": "derecha_tradicional",
        "share_validos_ideologia_derecha_populista": "derecha_populista",
        "share_validos_ideologia_derecha_extrema": "derecha_extrema",
    }

    base_vars = [
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
    ]
    struct_vars = [
        "anios_escolaridad_promedio_+18",
        "porcentaje_pobreza_multidimensional_2022",
        "ruralidad",
    ]
    demo_vars = [
        "inmigrantes_100mil_hab",
        "porcentaje_pob_ppoo",
        "denuncias_100mil_hab",
        "tricel_2025_1v_turnout",
    ]

    model_specs = [
        ("M1", base_vars),
        ("M2", base_vars + struct_vars),
        ("M3", base_vars + struct_vars + demo_vars),
    ]

    weight_col = "tricel_2025_1v_votos_validos"

    resumen_rows = []

    for outcome, label in outcomes.items():
        if outcome not in df.columns:
            raise ValueError(f"No se encontro el outcome requerido: {outcome}.")
        df[outcome] = pd.to_numeric(df[outcome], errors="coerce")
        all_rows = []
        for model_name, predictors in model_specs:
            predictors = [col for col in predictors if col in df.columns]
            result = fit_glm(df, outcome, predictors, weight_col)
            rows = extract_results(result, outcome, model_name)
            all_rows.append(rows)
            resumen_rows.append(
                {
                    "outcome": outcome,
                    "modelo": model_name,
                    "n": int(result.nobs),
                    "aic": result.aic,
                    "llf": result.llf,
                    "deviance": result.deviance,
                }
            )
        result_df = pd.concat(all_rows, ignore_index=True)
        result_df.to_csv(output_dir / f"05_modelos_{label}.csv", index=False)

    resumen_df = pd.DataFrame(resumen_rows)
    resumen_df.to_csv(output_dir / "05_modelos_resumen.csv", index=False)

    print("Resultados del Paso 5 guardados en:", output_dir)


if __name__ == "__main__":
    main()
