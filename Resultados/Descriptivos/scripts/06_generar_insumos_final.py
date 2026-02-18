from __future__ import annotations

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
import seaborn as sns

import geopandas as gpd
import statsmodels.api as sm
from scipy.special import expit


# ---------------------------------------------------------------------------
# Estilo académico global
# ---------------------------------------------------------------------------

def setup_academic_style() -> None:
    """Configura rcParams para figuras con calidad de publicación académica."""
    plt.rcParams.update({
        # Tipografía serif
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        # Tamaños base (context='paper' de seaborn escalará sobre esto)
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.title_fontsize": 9,
        # Spines y ticks
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.pad": 4,
        "ytick.major.pad": 4,
        # Grid
        "axes.grid": False,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.4,
        "grid.linestyle": "--",
        # Figura
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })
    sns.set_theme(style="ticks", context="paper", font="serif")


# Paleta coherente para todo el script
COLOR_KAST = "#1D3557"
COLOR_KAISER = "#C44E52"
COLOR_SCATTER = "#6C7A89"
COLOR_FILL = "#5B7C99"
MODEL_PALETTE = {"M1": "#A3C4D9", "M2": "#5B7C99", "M3": "#1D3557"}


SEED = 20260217
RNG = np.random.default_rng(SEED)
EPS = 1e-9


def find_project_root(script_path: Path) -> Path:
    candidates: list[Path] = []
    for seed in [script_path.parent, Path.cwd().resolve()]:
        for candidate in [seed, *seed.parents]:
            if candidate not in candidates:
                candidates.append(candidate)

    for candidate in candidates:
        if (
            (candidate / "Resultados").exists()
            and (candidate / "data" / "df_integrado").exists()
            and (candidate / "comunas_geo").exists()
        ):
            return candidate

    searched = "\n - ".join(str(path) for path in candidates[:12])
    raise FileNotFoundError(
        "No se pudo detectar la raiz del proyecto.\n"
        f"Rutas revisadas:\n - {searched}"
    )


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def normalize_text(value: str) -> str:
    text = str(value).strip().lower()
    text = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def load_data(base_dir: Path) -> pd.DataFrame:
    data_path = (
        base_dir
        / "data"
        / "df_integrado"
        / "df_integrado_sin_missing_ideologia.csv"
    )
    if not data_path.exists():
        raise FileNotFoundError(f"No se encontro el archivo requerido: {data_path}")

    df = pd.read_csv(data_path)
    if "codigo_comuna" in df.columns:
        df = df[df["codigo_comuna"] != 12202].copy()
    return df


def ensure_required_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "codigo_comuna",
        "tricel_2025_1v_votos_validos",
        "share_validos_jose_antonio_kast_rist",
        "share_validos_johannes_kaiser_barents_von_hohenhagen",
        "share_validos_ideologia_izquierda",
        "share_validos_ideologia_centro",
        "share_validos_ideologia_derecha_tradicional",
        "share_validos_ideologia_derecha_populista",
        "share_validos_ideologia_derecha_extrema",
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
        "share_religion_religion_o_credo_no_declarado",
        "poblacion_15_mas_con_religion",
        "Poblacion de 15 anos o mas",
        "Población de 15 años o más",
        "anios_escolaridad_promedio_+18",
        "porcentaje_pobreza_multidimensional_2022",
        "ruralidad",
        "inmigrantes_100mil_hab",
        "porcentaje_pob_ppoo",
        "denuncias_100mil_hab",
        "tricel_2025_1v_turnout",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "share_validos_jose_antonio_kast_rist" in df.columns:
        df["share_validos_kast"] = df["share_validos_jose_antonio_kast_rist"]

    if "share_validos_johannes_kaiser_barents_von_hohenhagen" in df.columns:
        df["share_validos_kaiser"] = df[
            "share_validos_johannes_kaiser_barents_von_hohenhagen"
        ]

    if (
        "share_validos_ideologia_derecha_extrema" not in df.columns
        and "share_validos_kast" in df.columns
        and "share_validos_kaiser" in df.columns
    ):
        df["share_validos_ideologia_derecha_extrema"] = (
            df["share_validos_kast"] + df["share_validos_kaiser"]
        )

    if "share_religion_religion_o_credo_no_declarado" in df.columns:
        df["share_religion_no_declarado"] = df[
            "share_religion_religion_o_credo_no_declarado"
        ]

    denom_col = None
    if "Población de 15 años o más" in df.columns:
        denom_col = "Población de 15 años o más"
    elif "Poblacion de 15 anos o mas" in df.columns:
        denom_col = "Poblacion de 15 anos o mas"

    if denom_col and "poblacion_15_mas_con_religion" in df.columns:
        df["share_religiosos_A"] = safe_divide(
            df["poblacion_15_mas_con_religion"], df[denom_col]
        )

    if (
        "share_religion_ninguna" in df.columns
        and "share_religion_no_declarado" in df.columns
    ):
        df["share_religiosos_B"] = (
            1
            - df["share_religion_ninguna"].fillna(0)
            - df["share_religion_no_declarado"].fillna(0)
        ).clip(lower=0, upper=1)

    ensure_required_columns(
        df,
        [
            "codigo_comuna",
            "tricel_2025_1v_votos_validos",
            "share_validos_kast",
            "share_validos_kaiser",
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
        ],
    )

    df["pct_religion_evangelica"] = df["share_religion_evangelica_o_protestante"] * 100
    df["pct_validos_kast"] = df["share_validos_kast"] * 100
    df["pct_validos_kaiser"] = df["share_validos_kaiser"] * 100
    comuna_col = None
    for candidate in ["Nombre Comuna", "nombre_comuna", "comuna", "Nombre Comuna 2018"]:
        if candidate in df.columns:
            comuna_col = candidate
            break
    if comuna_col is not None:
        df["comuna_label"] = df[comuna_col].astype(str).str.strip()
    else:
        df["comuna_label"] = df["codigo_comuna"].astype(str)

    return df


# Mapa: misma logica del 03_paso_3_mapas.py

def make_square_bounds(
    bounds: tuple[float, float, float, float], pad: float = 0.08
) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds
    width = maxx - minx
    height = maxy - miny
    side = max(width, height)
    side = side * (1 + pad)
    cx = (minx + maxx) / 2
    cy = (miny + maxy) / 2
    half = side / 2
    return (cx - half, cy - half, cx + half, cy + half)


def get_bounds_for_comunas(
    gdf: gpd.GeoDataFrame, comunas: list[str]
) -> tuple[float, float, float, float]:
    comunas_norm = {normalize_text(name) for name in comunas}
    subset = gdf[gdf["comuna_norm_geo"].isin(comunas_norm)]
    if subset.empty:
        raise ValueError("No se encontraron comunas para el inset solicitado.")
    return make_square_bounds(subset.total_bounds)


def plot_map_with_insets(
    gdf: gpd.GeoDataFrame,
    column: str,
    output_path: Path,
    inset_bounds: dict[str, tuple[float, float, float, float]],
    cmap,
) -> None:
    values = gdf[column].dropna()
    if values.empty:
        raise ValueError(
            f"La columna '{column}' no tiene datos no nulos para construir el mapa."
        )

    vmin = values.quantile(0.02)
    vmax = values.quantile(0.98)
    if vmin == vmax:
        vmin = values.min()
        vmax = values.max()
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    fig = plt.figure(figsize=(9, 10.5))
    main_ax = fig.add_axes([0.05, 0.05, 0.58, 0.9])

    gdf.plot(
        column=column,
        cmap=cmap,
        norm=norm,
        linewidth=0.12,
        edgecolor="#FAFAFA",
        ax=main_ax,
        legend=False,
        missing_kwds={"color": "#E8E8E8", "label": "Sin datos"},
    )
    main_ax.set_axis_off()
    main_ax.set_aspect("equal")

    # Rectángulos de referencia en mapa principal
    for bounds in inset_bounds.values():
        minx, miny, maxx, maxy = bounds
        rect = Rectangle(
            (minx, miny),
            maxx - minx,
            maxy - miny,
            fill=False,
            linewidth=0.5,
            edgecolor="#555555",
            linestyle="-",
        )
        main_ax.add_patch(rect)

    inset_positions = [
        [0.68, 0.67, 0.28, 0.28],
        [0.68, 0.37, 0.28, 0.28],
        [0.68, 0.07, 0.28, 0.28],
    ]
    inset_labels = list(inset_bounds.keys())
    inset_pretty_labels = {
        "gran_santiago": "Gran Santiago",
        "gran_valparaiso": "Gran Valparaíso",
        "gran_concepcion": "Gran Concepción",
    }

    for (name, bounds), position in zip(inset_bounds.items(), inset_positions):
        minx, miny, maxx, maxy = bounds
        inset_ax = fig.add_axes(position)
        subset = gdf.cx[minx:maxx, miny:maxy]
        subset.plot(
            column=column,
            cmap=cmap,
            norm=norm,
            linewidth=0.15,
            edgecolor="#FAFAFA",
            ax=inset_ax,
            legend=False,
            missing_kwds={"color": "#E8E8E8"},
        )
        inset_ax.set_xlim(minx, maxx)
        inset_ax.set_ylim(miny, maxy)
        inset_ax.set_axis_off()
        inset_ax.set_aspect("equal")
        inset_ax.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=inset_ax.transAxes,
                fill=False,
                linewidth=0.6,
                edgecolor="#555555",
            )
        )
        # Etiqueta del inset
        pretty = inset_pretty_labels.get(name, name)
        inset_ax.text(
            0.5, 1.03, pretty,
            transform=inset_ax.transAxes,
            ha="center", va="bottom",
            fontsize=7.5, fontstyle="italic", color="#333333",
        )

    # Colorbar con formato porcentaje
    cax = fig.add_axes([0.08, 0.025, 0.5, 0.015])
    sm_mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm_mappable.set_array([])
    cbar = fig.colorbar(sm_mappable, cax=cax, orientation="horizontal")
    cbar.ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    cbar.ax.tick_params(labelsize=7.5, length=3, width=0.4)
    cbar.outline.set_linewidth(0.4)

    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_figure_01_map(df: pd.DataFrame, base_dir: Path, output_path: Path) -> None:
    geo_path = base_dir / "comunas_geo" / "comunas.shp"
    if not geo_path.exists():
        raise FileNotFoundError(f"No se encontro shapefile: {geo_path}")

    gdf = gpd.read_file(geo_path)
    gdf["cod_comuna"] = pd.to_numeric(gdf["cod_comuna"], errors="coerce")
    gdf["comuna_norm_geo"] = gdf["Comuna"].map(normalize_text)

    map_df = df[["codigo_comuna", "share_religion_evangelica_o_protestante"]].copy()
    merged = gdf.merge(
        map_df, left_on="cod_comuna", right_on="codigo_comuna", how="left"
    )

    cmap = sns.color_palette("mako", as_cmap=True)

    gran_santiago = [
        "cerrillos",
        "cerro_navia",
        "conchali",
        "el_bosque",
        "estacion_central",
        "huechuraba",
        "independencia",
        "la_cisterna",
        "la_florida",
        "la_granja",
        "la_pintana",
        "la_reina",
        "las_condes",
        "lo_barnechea",
        "lo_espejo",
        "lo_prado",
        "macul",
        "maipu",
        "nunoa",
        "pedro_aguirre_cerda",
        "penalolen",
        "providencia",
        "pudahuel",
        "quilicura",
        "quinta_normal",
        "recoleta",
        "renca",
        "san_bernardo",
        "san_joaquin",
        "san_miguel",
        "san_ramon",
        "santiago",
        "vitacura",
        "puente_alto",
    ]
    gran_valparaiso = [
        "valparaiso",
        "vina_del_mar",
        "concon",
        "quilpue",
        "villa_alemana",
    ]
    gran_concepcion = [
        "concepcion",
        "talcahuano",
        "hualpen",
        "san_pedro_de_la_paz",
        "chiguayante",
        "penco",
        "coronel",
        "lota",
        "tome",
        "hualqui",
    ]

    inset_bounds = {
        "gran_santiago": get_bounds_for_comunas(gdf, gran_santiago),
        "gran_valparaiso": get_bounds_for_comunas(gdf, gran_valparaiso),
        "gran_concepcion": get_bounds_for_comunas(gdf, gran_concepcion),
    }

    plot_map_with_insets(
        gdf=merged,
        column="share_religion_evangelica_o_protestante",
        output_path=output_path,
        inset_bounds=inset_bounds,
        cmap=cmap,
    )


# Tablas y modelos

def generate_table_01(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    spec = [
        ("share_validos_kast", "Voto Kast (%)", True),
        ("share_validos_kaiser", "Voto Kaiser (%)", True),
        (
            "share_validos_ideologia_derecha_extrema",
            "Voto derecha extrema (%)",
            True,
        ),
        ("share_religion_evangelica_o_protestante", "Poblacion evangelica (%)", True),
        ("share_religion_catolica", "Poblacion catolica (%)", True),
        ("share_religion_ninguna", "Sin religion (%)", True),
        ("share_religion_no_declarado", "No declarado religion (%)", True),
        ("anios_escolaridad_promedio_+18", "Escolaridad promedio +18 (anios)", False),
        (
            "porcentaje_pobreza_multidimensional_2022",
            "Pobreza multidimensional 2022 (%)",
            True,
        ),
        ("ruralidad", "Ruralidad (dummy)", False),
        ("inmigrantes_100mil_hab", "Inmigrantes por 100 mil hab", False),
        ("porcentaje_pob_ppoo", "Poblacion pueblos originarios (%)", True),
        ("denuncias_100mil_hab", "Denuncias por 100 mil hab", False),
        ("tricel_2025_1v_turnout", "Turnout 1v 2025 (%)", True),
    ]

    rows = []
    for col, label, as_percent in spec:
        series = pd.to_numeric(df[col], errors="coerce")
        if as_percent:
            series = series * 100
        rows.append(
            {
                "variable": label,
                "n": int(series.notna().sum()),
                "media": series.mean(),
                "sd": series.std(),
                "p25": series.quantile(0.25),
                "mediana": series.median(),
                "p75": series.quantile(0.75),
                "min": series.min(),
                "max": series.max(),
            }
        )

    table = pd.DataFrame(rows)
    numeric_cols = ["media", "sd", "p25", "mediana", "p75", "min", "max"]
    table[numeric_cols] = table[numeric_cols].round(3)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="descriptivos", index=False)

    # Generar .tex
    tex_path = output_path.with_suffix(".tex")
    _write_tabla_01_tex(table, tex_path)

    return table


def _write_tabla_01_tex(table: pd.DataFrame, tex_path: Path) -> None:
    """Genera Tabla 1 (descriptivos) en formato LaTeX booktabs."""
    lines: list[str] = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Estad\'{\i}sticas descriptivas de variables clave (N\,=\,345 comunas)}")
    lines.append(r"  \label{tab:descriptivos}")
    lines.append(r"  \small")
    lines.append(r"  \begin{tabular}{l r r r r r r r r}")
    lines.append(r"    \toprule")
    lines.append(
        r"    Variable & $N$ & Media & DE & P25 & Mediana & P75 & M\'{\i}n & M\'{a}x \\"
    )
    lines.append(r"    \midrule")

    for _, row in table.iterrows():
        var = str(row["variable"]).replace("%", r"\%").replace("&", r"\&")
        vals = " & ".join(
            [
                f"{int(row['n'])}",
                f"{row['media']:.2f}",
                f"{row['sd']:.2f}",
                f"{row['p25']:.2f}",
                f"{row['mediana']:.2f}",
                f"{row['p75']:.2f}",
                f"{row['min']:.2f}",
                f"{row['max']:.2f}",
            ]
        )
        lines.append(f"    {var} & {vals} \\\\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(
        r"  \begin{tablenotes}[flushleft]\footnotesize"
    )
    lines.append(
        r"    \item \textit{Nota:} Variables de voto y religi\'{o}n expresadas en porcentajes (0--100)."
    )
    lines.append(
        r"    Shares originales (0--1) transformados para facilitar interpretaci\'{o}n."
    )
    lines.append(r"  \end{tablenotes}")
    lines.append(r"\end{table}")
    lines.append("")

    tex_path.write_text("\n".join(lines), encoding="utf-8")


def fit_fractional_logit(
    df: pd.DataFrame, outcome: str, predictors: list[str], weight_col: str
) -> tuple[sm.GLM, pd.DataFrame, pd.DataFrame]:
    used_cols = [outcome] + predictors + [weight_col]
    model_data = df[used_cols].dropna().copy()
    if model_data.empty:
        raise ValueError(f"Sin datos para estimar {outcome} con {predictors}.")

    y = model_data[outcome].clip(EPS, 1 - EPS)
    X = sm.add_constant(model_data[predictors], has_constant="add")
    weights = model_data[weight_col]

    model = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=weights)
    result = model.fit(cov_type="HC1")
    return result, model_data, X


def extract_model_rows(
    result: sm.GLM, outcome_label: str, model_name: str
) -> pd.DataFrame:
    conf_int = result.conf_int()
    rows = []
    for term in result.params.index:
        rows.append(
            {
                "outcome": outcome_label,
                "modelo": model_name,
                "termino": term,
                "coef_logit": result.params[term],
                "se_robusta": result.bse[term],
                "z": result.tvalues[term],
                "pvalor": result.pvalues[term],
                "ci95_low": conf_int.loc[term, 0],
                "ci95_high": conf_int.loc[term, 1],
                "n_obs": int(result.nobs),
            }
        )
    return pd.DataFrame(rows)


def draw_betas(result: sm.GLM, draws: int, rng: np.random.Generator) -> np.ndarray:
    params = np.asarray(result.params, dtype=float)
    cov = np.asarray(result.cov_params(), dtype=float)
    cov = (cov + cov.T) / 2
    try:
        return rng.multivariate_normal(params, cov, size=draws)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.clip(eigvals, 1e-12, None)
        cov_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        return rng.multivariate_normal(params, cov_psd, size=draws)


def compute_ame(
    result: sm.GLM,
    X: pd.DataFrame,
    weights: np.ndarray,
    var_name: str,
    rng: np.random.Generator,
    draws: int = 3000,
) -> tuple[float, float, float]:
    if var_name not in result.params.index:
        raise ValueError(f"La variable {var_name} no esta en el modelo.")

    param_order = list(result.params.index)
    X_mat = X[param_order].to_numpy(dtype=float)
    beta_hat = result.params.to_numpy(dtype=float)
    idx = param_order.index(var_name)

    eta_hat = X_mat @ beta_hat
    mu_hat = expit(eta_hat)
    slope_hat = beta_hat[idx] * mu_hat * (1 - mu_hat)
    ame_hat = float((slope_hat * weights).sum() / weights.sum())

    beta_draws = draw_betas(result, draws=draws, rng=rng)
    eta_draws = X_mat @ beta_draws.T
    mu_draws = expit(eta_draws)
    slope_draws = mu_draws * (1 - mu_draws) * beta_draws[:, idx]
    ame_draws = (slope_draws * weights[:, None]).sum(axis=0) / weights.sum()

    ci_low, ci_high = np.percentile(ame_draws, [2.5, 97.5])
    return ame_hat, float(ci_low), float(ci_high)


def compute_prediction_curve(
    result: sm.GLM,
    model_data: pd.DataFrame,
    predictors: list[str],
    key_var: str,
    grid: np.ndarray,
    rng: np.random.Generator,
    draws: int = 3000,
) -> pd.DataFrame:
    ref_values = {}
    w = model_data["tricel_2025_1v_votos_validos"].to_numpy(dtype=float)
    w_sum = w.sum()

    for col in predictors:
        values = model_data[col].to_numpy(dtype=float)
        ref_values[col] = float((values * w).sum() / w_sum)

    beta_draws = draw_betas(result, draws=draws, rng=rng)
    param_order = list(result.params.index)
    rows = []

    for value in grid:
        row_dict = {"const": 1.0}
        for col in predictors:
            row_dict[col] = ref_values[col]
        row_dict[key_var] = float(value)
        row_vec = np.array([row_dict[p] for p in param_order], dtype=float)

        eta_draws = beta_draws @ row_vec
        mu_draws = expit(eta_draws)
        mean_pred = float(mu_draws.mean())
        low_pred, high_pred = np.percentile(mu_draws, [2.5, 97.5])
        rows.append(
            {
                "x_share": value,
                "pred_share": mean_pred,
                "ci_low_share": float(low_pred),
                "ci_high_share": float(high_pred),
            }
        )

    return pd.DataFrame(rows)


def run_models_and_tables(df: pd.DataFrame, output_dir: Path) -> dict[str, dict[str, object]]:
    outcomes = {
        "kast": "share_validos_kast",
        "kaiser": "share_validos_kaiser",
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
    model_specs = {
        "M1": base_vars,
        "M2": base_vars + struct_vars,
        "M3": base_vars + struct_vars + demo_vars,
    }

    weight_col = "tricel_2025_1v_votos_validos"

    all_results: dict[str, dict[str, object]] = {"kast": {}, "kaiser": {}}
    for key, outcome in outcomes.items():
        rows_coef = []
        rows_summary = []
        for model_name, predictors in model_specs.items():
            result, model_data, X = fit_fractional_logit(
                df=df, outcome=outcome, predictors=predictors, weight_col=weight_col
            )
            rows_coef.append(
                extract_model_rows(result=result, outcome_label=key, model_name=model_name)
            )
            rows_summary.append(
                {
                    "outcome": key,
                    "modelo": model_name,
                    "n_obs": int(result.nobs),
                    "aic": float(result.aic),
                    "llf": float(result.llf),
                    "deviance": float(result.deviance),
                }
            )

            all_results[key][model_name] = {
                "result": result,
                "model_data": model_data,
                "X": X,
                "predictors": predictors,
            }

        coef_df = pd.concat(rows_coef, ignore_index=True)
        coef_df = coef_df.round(
            {
                "coef_logit": 4,
                "se_robusta": 4,
                "z": 3,
                "pvalor": 4,
                "ci95_low": 4,
                "ci95_high": 4,
            }
        )
        summary_df = pd.DataFrame(rows_summary).round(
            {"aic": 2, "llf": 3, "deviance": 3}
        )

        out_file = output_dir / (
            "Tabla_02_modelos_kast_final.xlsx"
            if key == "kast"
            else "Tabla_03_modelos_kaiser_final.xlsx"
        )
        with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
            coef_df.to_excel(writer, sheet_name="coeficientes", index=False)
            summary_df.to_excel(writer, sheet_name="resumen_modelos", index=False)

        # Generar .tex
        tex_file = out_file.with_suffix(".tex")
        candidate = "Kast" if key == "kast" else "Kaiser"
        tab_num = "2" if key == "kast" else "3"
        _write_model_table_tex(
            coef_df=coef_df,
            summary_df=summary_df,
            candidate=candidate,
            tab_num=tab_num,
            tex_path=tex_file,
        )

    return all_results


_VARIABLE_PRETTY: dict[str, str] = {
    "const": "Constante",
    "share_religion_evangelica_o_protestante": "Pob. evang\\'{e}lica",
    "share_religion_catolica": "Pob. cat\\'{o}lica",
    "share_religion_ninguna": "Sin religi\\'{o}n",
    "anios_escolaridad_promedio_+18": "Escolaridad promedio",
    "porcentaje_pobreza_multidimensional_2022": "Pobreza multidimensional",
    "ruralidad": "Ruralidad",
    "inmigrantes_100mil_hab": "Inmigrantes (100k hab)",
    "porcentaje_pob_ppoo": "Pueblos originarios",
    "denuncias_100mil_hab": "Denuncias (100k hab)",
    "tricel_2025_1v_turnout": "Turnout 1v 2025",
}


def _sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _write_model_table_tex(
    coef_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    candidate: str,
    tab_num: str,
    tex_path: Path,
) -> None:
    """Genera Tabla 2 o 3 (modelos fractional logit) en formato LaTeX booktabs.

    Formato estándar: variable como fila, M1/M2/M3 como columnas.
    Coeficiente con estrellas, SE robustos entre paréntesis debajo.
    Estadísticos de ajuste al final (N, AIC, log-verosimilitud, devianza).
    """
    models = ["M1", "M2", "M3"]

    # Obtener lista ordenada de variables (por aparición en M3)
    m3_terms = coef_df.loc[coef_df["modelo"] == "M3", "termino"].tolist()

    lines: list[str] = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(
        r"  \caption{Modelos fractional logit para voto por "
        + candidate
        + r" (M1--M3)}"
    )
    lines.append(r"  \label{tab:modelos_" + candidate.lower() + r"}")
    lines.append(r"  \small")
    lines.append(r"  \begin{tabular}{l c c c}")
    lines.append(r"    \toprule")
    lines.append(r"    & M1 & M2 & M3 \\")
    lines.append(r"    \midrule")

    for term in m3_terms:
        pretty = _VARIABLE_PRETTY.get(term, term.replace("_", " "))
        coef_cells: list[str] = []
        se_cells: list[str] = []
        for m in models:
            row = coef_df[(coef_df["modelo"] == m) & (coef_df["termino"] == term)]
            if row.empty:
                coef_cells.append("")
                se_cells.append("")
            else:
                r = row.iloc[0]
                stars = _sig_stars(float(r["pvalor"]))
                coef_cells.append(f"${r['coef_logit']:.4f}${stars}")
                se_cells.append(f"({r['se_robusta']:.4f})")

        lines.append(f"    {pretty} & " + " & ".join(coef_cells) + r" \\")
        lines.append(r"    & " + " & ".join(se_cells) + r" \\[3pt]")

    # Fit statistics
    lines.append(r"    \midrule")
    for stat_label, stat_col, fmt in [
        ("$N$", "n_obs", ".0f"),
        ("AIC", "aic", ".2f"),
        ("Log-verosimilitud", "llf", ".2f"),
        ("Devianza", "deviance", ".2f"),
    ]:
        vals: list[str] = []
        for m in models:
            srow = summary_df[summary_df["modelo"] == m]
            if srow.empty:
                vals.append("")
            else:
                vals.append(f"{srow.iloc[0][stat_col]:{fmt}}")
        lines.append(f"    {stat_label} & " + " & ".join(vals) + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"  \begin{tablenotes}[flushleft]\footnotesize")
    lines.append(
        r"    \item \textit{Nota:} Coeficientes logit con errores est\'{a}ndar robustos entre par\'{e}ntesis."
    )
    lines.append(
        r"    $^{***}p<0{,}001$; $^{**}p<0{,}01$; $^{*}p<0{,}05$."
    )
    lines.append(
        r"    Pesos: votos v\'{a}lidos por comuna."
    )
    lines.append(r"  \end{tablenotes}")
    lines.append(r"\end{table}")
    lines.append("")

    tex_path.write_text("\n".join(lines), encoding="utf-8")


def _latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "\\": r"\textbackslash{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _fmt_float(value: object, decimals: int = 4) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.{decimals}f}"


def _collect_model_detail_frames(
    all_results: dict[str, dict[str, object]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outcome_pretty = {"kast": "Kast", "kaiser": "Kaiser"}
    model_order = {"M1": 1, "M2": 2, "M3": 3}
    outcome_order = {"Kast": 1, "Kaiser": 2}

    coef_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []

    for outcome_key in ["kast", "kaiser"]:
        for model_name in ["M1", "M2", "M3"]:
            info = all_results[outcome_key][model_name]
            result = info["result"]

            coef_rows.append(
                extract_model_rows(
                    result=result,
                    outcome_label=outcome_key,
                    model_name=model_name,
                )
            )
            summary_rows.append(
                {
                    "outcome": outcome_key,
                    "modelo": model_name,
                    "n_obs": int(result.nobs),
                    "aic": float(result.aic),
                    "llf": float(result.llf),
                    "deviance": float(result.deviance),
                }
            )

    coef_df = pd.concat(coef_rows, ignore_index=True)
    coef_df["outcome"] = coef_df["outcome"].map(outcome_pretty).fillna(coef_df["outcome"])
    coef_df["_outcome_order"] = coef_df["outcome"].map(outcome_order).fillna(99)
    coef_df["_model_order"] = coef_df["modelo"].map(model_order).fillna(99)
    coef_df = coef_df.sort_values(
        by=["_outcome_order", "_model_order"],
        kind="stable",
    ).drop(columns=["_outcome_order", "_model_order"])

    summary_df = pd.DataFrame(summary_rows)
    summary_df["outcome"] = summary_df["outcome"].map(outcome_pretty).fillna(
        summary_df["outcome"]
    )
    summary_df["_outcome_order"] = summary_df["outcome"].map(outcome_order).fillna(99)
    summary_df["_model_order"] = summary_df["modelo"].map(model_order).fillna(99)
    summary_df = summary_df.sort_values(
        by=["_outcome_order", "_model_order"],
        kind="stable",
    ).drop(columns=["_outcome_order", "_model_order"])

    return coef_df, summary_df


def _collect_map_data(df: pd.DataFrame) -> pd.DataFrame:
    map_df = df[
        ["codigo_comuna", "comuna_label", "share_religion_evangelica_o_protestante"]
    ].copy()
    map_df["pct_religion_evangelica"] = (
        pd.to_numeric(map_df["share_religion_evangelica_o_protestante"], errors="coerce")
        * 100
    )
    map_df = map_df.dropna(subset=["pct_religion_evangelica"]).sort_values(
        "pct_religion_evangelica", ascending=False
    )
    return map_df[["codigo_comuna", "comuna_label", "pct_religion_evangelica"]]


def _collect_distribution_data(
    df: pd.DataFrame, bins: int = 28
) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = pd.to_numeric(df["pct_religion_evangelica"], errors="coerce").dropna().to_numpy(
        dtype=float
    )
    counts, edges = np.histogram(values, bins=bins)
    bins_df = pd.DataFrame(
        {
            "bin_id": np.arange(1, len(counts) + 1, dtype=int),
            "limite_inf": edges[:-1],
            "limite_sup": edges[1:],
            "n_comunas": counts.astype(int),
        }
    )

    s = pd.Series(values, name="pct_religion_evangelica")
    summary_df = pd.DataFrame(
        [
            {"metrica": "N", "valor": float(s.notna().sum())},
            {"metrica": "Media", "valor": float(s.mean())},
            {"metrica": "DE", "valor": float(s.std())},
            {"metrica": "P10", "valor": float(s.quantile(0.10))},
            {"metrica": "P25", "valor": float(s.quantile(0.25))},
            {"metrica": "P50", "valor": float(s.median())},
            {"metrica": "P75", "valor": float(s.quantile(0.75))},
            {"metrica": "P90", "valor": float(s.quantile(0.90))},
            {"metrica": "Mínimo", "valor": float(s.min())},
            {"metrica": "Máximo", "valor": float(s.max())},
        ]
    )
    return bins_df, summary_df


def _collect_heatmap_data(df: pd.DataFrame) -> pd.DataFrame:
    corr_spec = [
        ("share_validos_kast", "Voto Kast", True),
        ("share_validos_kaiser", "Voto Kaiser", True),
        ("share_religion_evangelica_o_protestante", "Evangélica", True),
        ("share_religion_catolica", "Católica", True),
        ("share_religion_ninguna", "Sin religión", True),
        ("share_religion_no_declarado", "No declarado", True),
        ("anios_escolaridad_promedio_+18", "Escolaridad", False),
        ("porcentaje_pobreza_multidimensional_2022", "Pobreza", True),
        ("ruralidad", "Ruralidad", True),
        ("inmigrantes_100mil_hab", "Inmigración", False),
        ("porcentaje_pob_ppoo", "Pueblos originarios", True),
        ("denuncias_100mil_hab", "Denuncias", False),
        ("tricel_2025_1v_turnout", "Participación", True),
    ]

    data: dict[str, pd.Series] = {}
    for col, label, as_percent in corr_spec:
        series = pd.to_numeric(df[col], errors="coerce")
        if as_percent:
            series = series * 100
        data[label] = series

    corr_df = pd.DataFrame(data)
    labels = list(corr_df.columns)
    rows: list[dict[str, object]] = []
    for i, var_a in enumerate(labels):
        for j, var_b in enumerate(labels):
            if j >= i:
                continue
            panel = corr_df[[var_a, var_b]].dropna()
            rows.append(
                {
                    "variable_a": var_a,
                    "variable_b": var_b,
                    "rho_spearman": float(panel[var_a].corr(panel[var_b], method="spearman")),
                    "n_par": int(len(panel)),
                }
            )

    return pd.DataFrame(rows)


def _collect_bivariado_data(df: pd.DataFrame) -> pd.DataFrame:
    x_col = "pct_religion_evangelica"
    rows = []
    for candidato, y_col in [("Kast", "pct_validos_kast"), ("Kaiser", "pct_validos_kaiser")]:
        panel = df[[x_col, y_col]].dropna().copy()
        x = panel[x_col].to_numpy(dtype=float)
        y = panel[y_col].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, deg=1)
        y_hat = slope * x + intercept
        ss_res = float(np.square(y - y_hat).sum())
        ss_tot = float(np.square(y - y.mean()).sum())
        r2 = np.nan if ss_tot <= 0 else 1 - (ss_res / ss_tot)

        rows.append(
            {
                "candidato": candidato,
                "n_obs": int(len(panel)),
                "pendiente_ols": float(slope),
                "intercepto_ols": float(intercept),
                "r2_ols": float(r2),
                "rho_pearson": float(panel[x_col].corr(panel[y_col], method="pearson")),
                "rho_spearman": float(panel[x_col].corr(panel[y_col], method="spearman")),
                "x_min": float(panel[x_col].min()),
                "x_max": float(panel[x_col].max()),
                "y_min": float(panel[y_col].min()),
                "y_max": float(panel[y_col].max()),
            }
        )

    return pd.DataFrame(rows)


def _collect_ame_data(all_results: dict[str, dict[str, object]]) -> pd.DataFrame:
    variable_labels = {
        "share_religion_evangelica_o_protestante": "Pob. evangélica",
        "share_religion_catolica": "Pob. católica",
        "share_religion_ninguna": "Sin religión",
    }
    rng_local = np.random.default_rng(SEED + 601)
    rows = []

    for outcome_key, outcome_label in [("kast", "Kast"), ("kaiser", "Kaiser")]:
        for model_name in ["M1", "M2", "M3"]:
            info = all_results[outcome_key][model_name]
            result = info["result"]
            X = info["X"]
            weights = info["model_data"]["tricel_2025_1v_votos_validos"].to_numpy(
                dtype=float
            )
            for var, label in variable_labels.items():
                ame, ci_low, ci_high = compute_ame(
                    result=result,
                    X=X,
                    weights=weights,
                    var_name=var,
                    rng=rng_local,
                    draws=2000,
                )
                rows.append(
                    {
                        "candidato": outcome_label,
                        "modelo": model_name,
                        "variable": label,
                        "ame_share": float(ame),
                        "ci_low_share": float(ci_low),
                        "ci_high_share": float(ci_high),
                        "efecto_pp_10pp_x": float(ame * 10),
                        "ci_low_pp_10pp_x": float(ci_low * 10),
                        "ci_high_pp_10pp_x": float(ci_high * 10),
                    }
                )

    return pd.DataFrame(rows)


def _collect_prediction_data(
    all_results: dict[str, dict[str, object]],
    df: pd.DataFrame,
) -> pd.DataFrame:
    rng_local = np.random.default_rng(SEED + 602)
    x_max_real = float(df["pct_religion_evangelica"].max())
    grid = np.linspace(0, x_max_real * 1.05, 100)
    rows = []

    for outcome_key, outcome_label in [("kast", "Kast"), ("kaiser", "Kaiser")]:
        info = all_results[outcome_key]["M3"]
        pred_df = compute_prediction_curve(
            result=info["result"],
            model_data=info["model_data"],
            predictors=list(info["predictors"]),
            key_var="share_religion_evangelica_o_protestante",
            grid=grid / 100.0,
            rng=rng_local,
            draws=2000,
        )
        pred_df = pred_df.copy()
        pred_df["candidato"] = outcome_label
        rows.append(pred_df)

    out_df = pd.concat(rows, ignore_index=True)
    out_df["x_pct_evangelica"] = out_df["x_share"] * 100
    out_df["pred_pct_voto"] = out_df["pred_share"] * 100
    out_df["ci_low_pct_voto"] = out_df["ci_low_share"] * 100
    out_df["ci_high_pct_voto"] = out_df["ci_high_share"] * 100
    return out_df[
        [
            "candidato",
            "x_pct_evangelica",
            "pred_pct_voto",
            "ci_low_pct_voto",
            "ci_high_pct_voto",
        ]
    ]


def _collect_butterfly_data(
    all_results: dict[str, dict[str, object]]
) -> pd.DataFrame:
    vars_interest = [
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
        "ruralidad",
        "porcentaje_pobreza_multidimensional_2022",
        "anios_escolaridad_promedio_+18",
        "porcentaje_pob_ppoo",
    ]
    labels_map = {
        "share_religion_evangelica_o_protestante": "Pob. evangélica",
        "share_religion_catolica": "Pob. católica",
        "share_religion_ninguna": "Sin religión",
        "ruralidad": "Ruralidad",
        "porcentaje_pobreza_multidimensional_2022": "Pobreza multidimensional",
        "anios_escolaridad_promedio_+18": "Años escolaridad",
        "porcentaje_pob_ppoo": "Pueblos originarios",
    }

    m3_kast = all_results["kast"]["M3"]["result"].params
    m3_kaiser = all_results["kaiser"]["M3"]["result"].params
    rows = []
    for var in vars_interest:
        coef_kast = float(m3_kast.get(var, np.nan))
        coef_kaiser = float(m3_kaiser.get(var, np.nan))
        rows.append(
            {
                "variable": labels_map[var],
                "coef_kast": coef_kast,
                "coef_kaiser": coef_kaiser,
                "diferencia_kast_menos_kaiser": coef_kast - coef_kaiser,
            }
        )
    return pd.DataFrame(rows)


def write_resultados_modelo_tex(
    df: pd.DataFrame,
    descriptivos_df: pd.DataFrame,
    all_results: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    coef_df, summary_df = _collect_model_detail_frames(all_results=all_results)
    map_df = _collect_map_data(df=df)
    dist_bins_df, dist_summary_df = _collect_distribution_data(df=df, bins=28)
    heatmap_df = _collect_heatmap_data(df=df)
    bivariado_df = _collect_bivariado_data(df=df)
    ame_df = _collect_ame_data(all_results=all_results)
    pred_df = _collect_prediction_data(all_results=all_results, df=df)
    butterfly_df = _collect_butterfly_data(all_results=all_results)

    lines: list[str] = []
    lines.append("% Archivo auto-generado por 06_generar_insumos_final.py")
    lines.append("% Requiere \\usepackage{booktabs,longtable}")
    lines.append(r"\section*{Resultados estad\'{i}sticos completos}")
    lines.append("")

    lines.append(r"\subsection*{A. Estad\'{i}sticos descriptivos}")
    lines.append(r"\begin{longtable}{l r r r r r r r r}")
    lines.append(
        r"\caption{Detalle completo de estad\'{i}sticos descriptivos}\label{tab:resultados_descriptivos_completos}\\"
    )
    lines.append(r"\toprule")
    lines.append(
        r"Variable & $N$ & Media & DE & P25 & Mediana & P75 & M\'{i}n & M\'{a}x \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(
        r"Variable & $N$ & Media & DE & P25 & Mediana & P75 & M\'{i}n & M\'{a}x \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in descriptivos_df.iterrows():
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["variable"]),
                    str(int(row["n"])),
                    _fmt_float(row["media"], 4),
                    _fmt_float(row["sd"], 4),
                    _fmt_float(row["p25"], 4),
                    _fmt_float(row["mediana"], 4),
                    _fmt_float(row["p75"], 4),
                    _fmt_float(row["min"], 4),
                    _fmt_float(row["max"], 4),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\subsection*{B. Resultados inferenciales: modelos M1, M2 y M3}")
    lines.append(r"\subsubsection*{B.1 Estad\'{i}sticos de ajuste}")
    lines.append(r"\begin{longtable}{l l r r r r}")
    lines.append(
        r"\caption{Ajuste de modelos fractional logit (Kast y Kaiser)}\label{tab:resultados_ajuste_modelos}\\"
    )
    lines.append(r"\toprule")
    lines.append(r"Candidato & Modelo & $N$ & AIC & Log-verosimilitud & Devianza \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Candidato & Modelo & $N$ & AIC & Log-verosimilitud & Devianza \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in summary_df.iterrows():
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["outcome"]),
                    _latex_escape(row["modelo"]),
                    f"{int(row['n_obs'])}",
                    _fmt_float(row["aic"], 6),
                    _fmt_float(row["llf"], 6),
                    _fmt_float(row["deviance"], 6),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\subsubsection*{B.2 Coeficientes completos}")
    lines.append(r"\scriptsize")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\begin{longtable}{l l p{4.6cm} r r r r r r r}")
    lines.append(
        r"\caption{Detalle absoluto de coeficientes y estad\'{i}sticos inferenciales por modelo}\label{tab:resultados_coeficientes_completos}\\"
    )
    lines.append(r"\toprule")
    lines.append(
        r"Candidato & Modelo & T\'{e}rmino & Coef. logit & SE robusta & $z$ & $p$-valor & IC95\% inf. & IC95\% sup. & $N$ \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(
        r"Candidato & Modelo & T\'{e}rmino & Coef. logit & SE robusta & $z$ & $p$-valor & IC95\% inf. & IC95\% sup. & $N$ \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in coef_df.iterrows():
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["outcome"]),
                    _latex_escape(row["modelo"]),
                    _latex_escape(row["termino"]),
                    _fmt_float(row["coef_logit"], 6),
                    _fmt_float(row["se_robusta"], 6),
                    _fmt_float(row["z"], 6),
                    _fmt_float(row["pvalor"], 6),
                    _fmt_float(row["ci95_low"], 6),
                    _fmt_float(row["ci95_high"], 6),
                    f"{int(row['n_obs'])}",
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append(r"\setlength{\tabcolsep}{6pt}")
    lines.append(r"\normalsize")
    lines.append("")

    lines.append(r"\subsection*{C. Respaldo de resultados por figura y gr\'{a}fico}")
    lines.append(r"\paragraph{Figura 01: mapa de poblaci\'{o}n evang\'{e}lica por comuna}")
    lines.append(r"\begin{longtable}{r p{5.5cm} r}")
    lines.append(
        r"\caption{Datos base del mapa (ordenados por porcentaje evang\'{e}lico)}\label{tab:fig01_mapa_datos}\\"
    )
    lines.append(r"\toprule")
    lines.append(r"Código comuna & Comuna & \% evangélica \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Código comuna & Comuna & \% evangélica \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in map_df.iterrows():
        lines.append(
            " & ".join(
                [
                    f"{int(row['codigo_comuna'])}",
                    _latex_escape(row["comuna_label"]),
                    _fmt_float(row["pct_religion_evangelica"], 4),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\paragraph{Figura 02: distribuci\'{o}n de poblaci\'{o}n evang\'{e}lica}")
    lines.append(r"\begin{longtable}{l r}")
    lines.append(
        r"\caption{Resumen estad\'{i}stico de la distribuci\'{o}n (\% evang\'{e}lica)}\label{tab:fig02_resumen}\\"
    )
    lines.append(r"\toprule")
    lines.append(r"Métrica & Valor \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Métrica & Valor \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in dist_summary_df.iterrows():
        decimals = 0 if str(row["metrica"]) == "N" else 4
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["metrica"]),
                    _fmt_float(row["valor"], decimals),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\begin{longtable}{r r r r}")
    lines.append(
        r"\caption{Frecuencias por bin del histograma (\% evang\'{e}lica)}\label{tab:fig02_bins}\\"
    )
    lines.append(r"\toprule")
    lines.append(r"Bin & Límite inferior & Límite superior & Comunas \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Bin & Límite inferior & Límite superior & Comunas \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in dist_bins_df.iterrows():
        lines.append(
            " & ".join(
                [
                    f"{int(row['bin_id'])}",
                    _fmt_float(row["limite_inf"], 4),
                    _fmt_float(row["limite_sup"], 4),
                    f"{int(row['n_comunas'])}",
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\paragraph{Figura 03: correlaciones de Spearman (heatmap)}")
    lines.append(r"\begin{longtable}{p{4.0cm} p{4.0cm} r r}")
    lines.append(
        r"\caption{Correlaciones de Spearman por par de variables (triángulo inferior)}\label{tab:fig03_spearman_pares}\\"
    )
    lines.append(r"\toprule")
    lines.append(r"Variable A & Variable B & $\rho$ Spearman & $N$ \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Variable A & Variable B & $\rho$ Spearman & $N$ \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in heatmap_df.iterrows():
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["variable_a"]),
                    _latex_escape(row["variable_b"]),
                    _fmt_float(row["rho_spearman"], 6),
                    f"{int(row['n_par'])}",
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\paragraph{Figuras 04 y 05: asociaciones bivariadas}")
    lines.append(r"\begin{longtable}{l r r r r r r r r r r}")
    lines.append(
        r"\caption{Resumen num\'{e}rico de las rectas bivariadas (\% evang\'{e}lica vs. voto)}\label{tab:fig04_05_bivariado}\\"
    )
    lines.append(r"\toprule")
    lines.append(
        r"Candidato & $N$ & Pendiente & Intercepto & $R^2$ & $\rho_P$ & $\rho_S$ & $x_{min}$ & $x_{max}$ & $y_{min}$ & $y_{max}$ \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(
        r"Candidato & $N$ & Pendiente & Intercepto & $R^2$ & $\rho_P$ & $\rho_S$ & $x_{min}$ & $x_{max}$ & $y_{min}$ & $y_{max}$ \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in bivariado_df.iterrows():
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["candidato"]),
                    f"{int(row['n_obs'])}",
                    _fmt_float(row["pendiente_ols"], 6),
                    _fmt_float(row["intercepto_ols"], 6),
                    _fmt_float(row["r2_ols"], 6),
                    _fmt_float(row["rho_pearson"], 6),
                    _fmt_float(row["rho_spearman"], 6),
                    _fmt_float(row["x_min"], 4),
                    _fmt_float(row["x_max"], 4),
                    _fmt_float(row["y_min"], 4),
                    _fmt_float(row["y_max"], 4),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\paragraph{Figura 06A: efectos marginales promedio (AME)}")
    lines.append(r"\begin{longtable}{l l p{3.5cm} r r r r r r}")
    lines.append(
        r"\caption{AME por candidato, modelo y variable religiosa}\label{tab:fig06a_ame}\\"
    )
    lines.append(r"\toprule")
    lines.append(
        r"Candidato & Modelo & Variable & AME (share) & IC95\% inf. & IC95\% sup. & Efecto pp (+10pp) & IC95\% inf. & IC95\% sup. \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(
        r"Candidato & Modelo & Variable & AME (share) & IC95\% inf. & IC95\% sup. & Efecto pp (+10pp) & IC95\% inf. & IC95\% sup. \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in ame_df.iterrows():
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["candidato"]),
                    _latex_escape(row["modelo"]),
                    _latex_escape(row["variable"]),
                    _fmt_float(row["ame_share"], 6),
                    _fmt_float(row["ci_low_share"], 6),
                    _fmt_float(row["ci_high_share"], 6),
                    _fmt_float(row["efecto_pp_10pp_x"], 6),
                    _fmt_float(row["ci_low_pp_10pp_x"], 6),
                    _fmt_float(row["ci_high_pp_10pp_x"], 6),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\paragraph{Figura 06C: predicciones de voto para comunas evangélicas (modelo M3)}")
    lines.append(r"\begin{longtable}{l r r r r}")
    lines.append(
        r"\caption{Curvas de predicci\'{o}n de voto seg\'{u}n \% evang\'{e}lica (Kast y Kaiser)}\label{tab:fig06c_predicciones}\\"
    )
    lines.append(r"\toprule")
    lines.append(
        r"Candidato & \% evangélica & Voto predicho (\%) & IC95\% inf. (\%) & IC95\% sup. (\%) \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(
        r"Candidato & \% evangélica & Voto predicho (\%) & IC95\% inf. (\%) & IC95\% sup. (\%) \\"
    )
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in pred_df.iterrows():
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["candidato"]),
                    _fmt_float(row["x_pct_evangelica"], 4),
                    _fmt_float(row["pred_pct_voto"], 6),
                    _fmt_float(row["ci_low_pct_voto"], 6),
                    _fmt_float(row["ci_high_pct_voto"], 6),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    lines.append(r"\paragraph{Figura 07: coeficientes comparados (butterfly, modelo M3)}")
    lines.append(r"\begin{longtable}{p{4.0cm} r r r}")
    lines.append(
        r"\caption{Datos del gr\'{a}fico butterfly (M3)}\label{tab:fig07_butterfly}\\"
    )
    lines.append(r"\toprule")
    lines.append(r"Variable & Coef. Kast & Coef. Kaiser & Dif. (Kast - Kaiser) \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Variable & Coef. Kast & Coef. Kaiser & Dif. (Kast - Kaiser) \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in butterfly_df.iterrows():
        lines.append(
            " & ".join(
                [
                    _latex_escape(row["variable"]),
                    _fmt_float(row["coef_kast"], 6),
                    _fmt_float(row["coef_kaiser"], 6),
                    _fmt_float(row["diferencia_kast_menos_kaiser"], 6),
                ]
            )
            + r" \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


# Figuras

def plot_figure_02_distribution(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    data = df["pct_religion_evangelica"].dropna()
    sns.histplot(
        data,
        bins=28,
        kde=False,
        color=COLOR_FILL,
        edgecolor="white",
        linewidth=0.5,
        alpha=0.85,
        ax=ax,
    )
    # KDE superpuesta como línea
    sns.kdeplot(
        data,
        color="#1A1A2E",
        linewidth=1.2,
        ax=ax,
    )

    ax.set_xlabel("Población evangélica (%)")
    ax.set_ylabel("Número de comunas")
    ax.set_xlim(left=0)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figure_03_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    corr_spec = [
        ("share_validos_kast", "Voto Kast", True),
        ("share_validos_kaiser", "Voto Kaiser", True),
        ("share_religion_evangelica_o_protestante", "Evangélica", True),
        ("share_religion_catolica", "Católica", True),
        ("share_religion_ninguna", "Sin religión", True),
        ("share_religion_no_declarado", "No declarado", True),
        ("anios_escolaridad_promedio_+18", "Escolaridad", False),
        ("porcentaje_pobreza_multidimensional_2022", "Pobreza", True),
        ("ruralidad", "Ruralidad", True),
        ("inmigrantes_100mil_hab", "Inmigración", False),
        ("porcentaje_pob_ppoo", "Pueblos originarios", True),
        ("denuncias_100mil_hab", "Denuncias", False),
        ("tricel_2025_1v_turnout", "Participación", True),
    ]

    data = {}
    for col, label, as_percent in corr_spec:
        series = pd.to_numeric(df[col], errors="coerce")
        if as_percent:
            series = series * 100
        data[label] = series
    corr_df = pd.DataFrame(data)

    spearman = corr_df.corr(method="spearman")

    # Máscara triangular superior
    mask = np.triu(np.ones_like(spearman, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(9, 8))
    # Habilitar spines para el heatmap
    for spine in ax.spines.values():
        spine.set_visible(False)

    cmap_heat = plt.cm.RdBu_r
    hm = sns.heatmap(
        spearman,
        ax=ax,
        mask=mask,
        cmap=cmap_heat,
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        cbar_kws={
            "shrink": 0.75,
            "aspect": 25,
            "label": "ρ de Spearman",
        },
        annot_kws={"fontsize": 7, "color": "#222222"},
        linewidths=0.8,
        linecolor="white",
    )

    # Colorbar styling
    cbar = hm.collections[0].colorbar
    cbar.ax.tick_params(labelsize=7, length=2, width=0.4)
    cbar.outline.set_linewidth(0.4)

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=40,
        ha="right",
        rotation_mode="anchor",
        fontsize=8,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    ax.tick_params(axis="both", length=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figure_04_05_bivariado_grid(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True, sharey=True)

    x = df["pct_religion_evangelica"]
    y_kast = df["pct_validos_kast"]
    y_kaiser = df["pct_validos_kaiser"]

    xlim = (float(max(0, x.min() - 1.0)), float(min(100, x.max() + 1.0)))
    ymin_all = min(y_kast.min(), y_kaiser.min())
    ymax_all = max(y_kast.max(), y_kaiser.max())
    ylim = (float(max(0, ymin_all - 1.0)), float(min(100, ymax_all + 1.0)))

    specs = [
        ("pct_validos_kast", "% voto Kast", "Kast"),
        ("pct_validos_kaiser", "% voto Kaiser", "Kaiser"),
    ]

    for ax, (y_col, y_label, title) in zip(axes, specs):
        sns.regplot(
            x="pct_religion_evangelica",
            y=y_col,
            data=df,
            ax=ax,
            scatter_kws={"alpha": 0.6, "s": 18, "color": "#4C72B0"},
            line_kws={"color": "#1B4F72", "lw": 2},
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("% población evangélica")
        ax.set_ylabel(y_label)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

        # Seleccionar comunas para etiquetar: outliers + extremos de cuadrantes
        panel = df[["pct_religion_evangelica", y_col, "comuna_label"]].dropna().copy()
        if len(panel) >= 5:
            x_vals = panel["pct_religion_evangelica"].to_numpy(dtype=float)
            y_vals = panel[y_col].to_numpy(dtype=float)

            # Outliers por residuo
            slope, intercept = np.polyfit(x_vals, y_vals, deg=1)
            panel["abs_resid"] = np.abs(y_vals - (slope * x_vals + intercept))
            outliers = panel.nlargest(5, "abs_resid")

            # Extremos por cuadrante (mediana como umbral)
            x_med = panel["pct_religion_evangelica"].median()
            y_med = panel[y_col].median()

            quadrant_picks = pd.DataFrame()
            # baja evang + bajo voto
            q = panel[(panel["pct_religion_evangelica"] <= x_med) & (panel[y_col] <= y_med)]
            if not q.empty:
                quadrant_picks = pd.concat([quadrant_picks, q.nsmallest(1, y_col)])
            # baja evang + alto voto
            q = panel[(panel["pct_religion_evangelica"] <= x_med) & (panel[y_col] > y_med)]
            if not q.empty:
                quadrant_picks = pd.concat([quadrant_picks, q.nlargest(1, y_col)])
            # alta evang + bajo voto
            q = panel[(panel["pct_religion_evangelica"] > x_med) & (panel[y_col] <= y_med)]
            if not q.empty:
                quadrant_picks = pd.concat([quadrant_picks, q.nsmallest(1, y_col)])
            # alta evang + alto voto
            q = panel[(panel["pct_religion_evangelica"] > x_med) & (panel[y_col] > y_med)]
            if not q.empty:
                quadrant_picks = pd.concat([quadrant_picks, q.nlargest(1, y_col)])

            # Combinar sin duplicados
            labeled = pd.concat([outliers, quadrant_picks]).drop_duplicates(
                subset="comuna_label"
            )

            for _, row in labeled.iterrows():
                ax.annotate(
                    row["comuna_label"],
                    (row["pct_religion_evangelica"], row[y_col]),
                    textcoords="offset points",
                    xytext=(0, 5),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#303030",
                )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figure_06a_ame(
    all_results: dict[str, dict[str, object]],
    output_path: Path,
    rng: np.random.Generator,
) -> None:
    model_colors = {"M1": "#A8DADC", "M2": "#457B9D", "M3": "#1D3557"}
    variable_labels = {
        "share_religion_evangelica_o_protestante": "Pob. evangélica",
        "share_religion_catolica": "Pob. católica",
        "share_religion_ninguna": "Sin religión",
    }

    rows = []
    for outcome_key, outcome_label in [("kast", "Kast"), ("kaiser", "Kaiser")]:
        for model_name in ["M1", "M2", "M3"]:
            info = all_results[outcome_key][model_name]
            result = info["result"]
            X = info["X"]
            weights = info["model_data"]["tricel_2025_1v_votos_validos"].to_numpy(
                dtype=float
            )
            for var in [
                "share_religion_evangelica_o_protestante",
                "share_religion_catolica",
                "share_religion_ninguna",
            ]:
                ame, _, _ = compute_ame(
                    result=result,
                    X=X,
                    weights=weights,
                    var_name=var,
                    rng=rng,
                    draws=2000,
                )
                rows.append(
                    {
                        "outcome": outcome_label,
                        "modelo": model_name,
                        "variable": variable_labels[var],
                        "effect": ame * 10,
                    }
                )

    df_plot = pd.DataFrame(rows)

    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5), sharex=False)

    for i, outcome in enumerate(["Kast", "Kaiser"]):
        ax = axes3[i]
        subset = df_plot[df_plot["outcome"] == outcome]

        sns.stripplot(
            data=subset,
            x="effect",
            y="variable",
            hue="modelo",
            palette=model_colors,
            size=10,
            ax=ax,
            jitter=False,
            dodge=True,
            orient="h",
        )

        ax.set_title(outcome, fontsize=14)
        ax.axvline(0, color="gray", linestyle="--", alpha=0.7)
        ax.set_xlabel("Efecto estimado (pp)")
        ax.set_ylabel("")
        if i == 1:
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()
        else:
            ax.legend(title="Modelo", loc="upper left")

    fig3.tight_layout()
    fig3.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig3)


def plot_figure_06c_predictions_mejorado(
    all_results: dict[str, dict[str, object]],
    df: pd.DataFrame,
    output_path: Path,
    rng: np.random.Generator,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))

    colors = {"kast": COLOR_KAST, "kaiser": COLOR_KAISER}
    labels = {"kast": "J.A. Kast", "kaiser": "J. Kaiser"}

    x_max_real = float(df["pct_religion_evangelica"].max())
    grid = np.linspace(0, x_max_real * 1.05, 100)

    # Scatter de datos observados
    ax.scatter(
        df["pct_religion_evangelica"],
        df["pct_validos_kast"],
        alpha=0.10,
        color=colors["kast"],
        s=10,
        edgecolors="none",
        label="_nolegend_",
    )
    ax.scatter(
        df["pct_religion_evangelica"],
        df["pct_validos_kaiser"],
        alpha=0.10,
        color=colors["kaiser"],
        s=10,
        edgecolors="none",
        label="_nolegend_",
    )

    for outcome_key in ["kast", "kaiser"]:
        info = all_results[outcome_key]["M3"]
        result = info["result"]
        model_data = info["model_data"]
        predictors = list(info["predictors"])

        pred_df = compute_prediction_curve(
            result=result,
            model_data=model_data,
            predictors=predictors,
            key_var="share_religion_evangelica_o_protestante",
            grid=grid / 100.0,
            rng=rng,
            draws=2000,
        )

        x_pct = pred_df["x_share"] * 100
        y_pct = pred_df["pred_share"] * 100
        low_pct = pred_df["ci_low_share"] * 100
        high_pct = pred_df["ci_high_share"] * 100

        ax.plot(
            x_pct, y_pct,
            color=colors[outcome_key], lw=2.2,
            label=labels[outcome_key], zorder=4,
        )
        ax.fill_between(
            x_pct, low_pct, high_pct,
            color=colors[outcome_key],
            alpha=0.12,
            linewidth=0,
            zorder=3,
        )

    ax.set_xlabel("Población evangélica en la comuna (%)")
    ax.set_ylabel("Voto predicho (%)")

    ymax = max(df["pct_validos_kast"].max(), df["pct_validos_kaiser"].max()) + 5
    ax.set_xlim(0, x_max_real * 1.05)
    ax.set_ylim(0, ymax)

    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.20, linewidth=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figure_07_butterfly_m3(
    all_results: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    m3_kast = all_results["kast"]["M3"]["result"].params
    m3_kaiser = all_results["kaiser"]["M3"]["result"].params

    vars_interest = [
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
        "ruralidad",
        "porcentaje_pobreza_multidimensional_2022",
        "anios_escolaridad_promedio_+18",
        "porcentaje_pob_ppoo",
    ]

    labels_map = {
        "share_religion_evangelica_o_protestante": "Pob. evangélica",
        "share_religion_catolica": "Pob. católica",
        "share_religion_ninguna": "Sin religión",
        "ruralidad": "Ruralidad",
        "porcentaje_pobreza_multidimensional_2022": "Pobreza multidimensional",
        "anios_escolaridad_promedio_+18": "Años escolaridad",
        "porcentaje_pob_ppoo": "Pueblos originarios",
    }

    plot_data = pd.DataFrame(
        {
            "Variable": [labels_map[v] for v in vars_interest],
            "Kast": [float(m3_kast.get(v, 0.0)) for v in vars_interest],
            "Kaiser": [float(m3_kaiser.get(v, 0.0)) for v in vars_interest],
        }
    )
    plot_data = plot_data.sort_values("Kast", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    y = np.arange(len(plot_data))
    height = 0.35

    rects_kaiser = ax.barh(
        y - height / 2,
        plot_data["Kaiser"],
        height,
        label="J. Kaiser",
        color=COLOR_KAISER,
        edgecolor="#333333",
        linewidth=0.3,
        alpha=0.88,
    )
    rects_kast = ax.barh(
        y + height / 2,
        plot_data["Kast"],
        height,
        label="J.A. Kast",
        color=COLOR_KAST,
        edgecolor="#333333",
        linewidth=0.3,
        alpha=0.88,
    )

    ax.axvline(0, color="#333333", linewidth=0.7, linestyle="-", zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_data["Variable"], fontsize=8.5)
    ax.set_xlabel("Coeficiente logit")

    # Etiquetas de valor
    def autolabel(rects) -> None:
        for rect in rects:
            width = rect.get_width()
            label_val = f"{width:.2f}"
            align = "left" if width > 0 else "right"
            ax.annotate(
                label_val,
                xy=(width, rect.get_y() + rect.get_height() / 2),
                xytext=(3 if width > 0 else -3, 0),
                textcoords="offset points",
                ha=align,
                va="center",
                fontsize=6.5,
                color="#444444",
            )

    autolabel(rects_kast)
    autolabel(rects_kaiser)

    limit = max(abs(plot_data["Kast"]).max(), abs(plot_data["Kaiser"]).max()) + 1
    ax.set_xlim(-limit, limit)
    ax.grid(axis="x", linestyle="--", alpha=0.20, linewidth=0.4)

    ax.legend(
        loc="lower right", frameon=False,
        fontsize=8, ncol=1,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    script_path = Path(__file__).resolve()
    base_dir = find_project_root(script_path)
    output_dir = base_dir / "Resultados" / "Insumos_final"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Limpia archivos reemplazados por nueva version (bivariado separado -> grid unico).
    obsolete = [
        output_dir / "Figura_04_bivariado_evangelica_kast_final.png",
        output_dir / "Figura_05_bivariado_evangelica_kaiser_final.png",
    ]
    for old_path in obsolete:
        if old_path.exists():
            old_path.unlink()

    setup_academic_style()

    df = load_data(base_dir)
    df = prepare_dataframe(df)

    descriptivos_df = generate_table_01(df, output_dir / "Tabla_01_descriptivos_final.xlsx")
    all_results = run_models_and_tables(df=df, output_dir=output_dir)
    write_resultados_modelo_tex(
        df=df,
        descriptivos_df=descriptivos_df,
        all_results=all_results,
        output_path=output_dir / "resultados_modelo.tex",
    )

    generate_figure_01_map(df, base_dir, output_dir / "Figura_01_mapa_evangelica_final.png")
    plot_figure_02_distribution(
        df=df,
        output_path=output_dir / "Figura_02_distribucion_evangelica_final.png",
    )
    plot_figure_03_heatmap(
        df=df,
        output_path=output_dir / "Figura_03_heatmap_correlaciones_final.png",
    )
    plot_figure_04_05_bivariado_grid(
        df=df,
        output_path=output_dir / "Figura_04_05_bivariados_evangelica_final.png",
    )
    plot_figure_06a_ame(
        all_results=all_results,
        output_path=output_dir / "Figura_06A_ame_kast_kaiser_final.png",
        rng=RNG,
    )
    plot_figure_06c_predictions_mejorado(
        all_results=all_results,
        df=df,
        output_path=output_dir / "Figura_06C_predicciones_kast_kaiser_final.png",
        rng=RNG,
    )
    plot_figure_07_butterfly_m3(
        all_results=all_results,
        output_path=output_dir / "Figura_07_opcional_butterfly_m3_final.png",
    )

    generated = sorted(
        [path.name for path in output_dir.glob("*_final.*")]
        + [path.name for path in output_dir.glob("resultados_modelo.tex")]
    )
    print("Archivos generados en:", output_dir)
    for filename in generated:
        print(" -", filename)


if __name__ == "__main__":
    main()
