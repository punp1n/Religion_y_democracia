from __future__ import annotations

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
import seaborn as sns

import geopandas as gpd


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


def find_project_root(script_path: Path) -> Path:
    candidates: list[Path] = []
    for seed in [script_path.parent, Path.cwd().resolve()]:
        for candidate in [seed, *seed.parents]:
            if candidate not in candidates:
                candidates.append(candidate)

    for candidate in candidates:
        has_required_dirs = (
            (candidate / "Resultados").exists()
            and (candidate / "data" / "df_integrado").exists()
            and (candidate / "comunas_geo").exists()
        )
        if has_required_dirs:
            return candidate

    searched = "\n - ".join(str(path) for path in candidates[:12])
    raise FileNotFoundError(
        "No se pudo detectar la raiz del proyecto. "
        "Asegura ejecutar el script dentro del repo o desde una ruta relacionada.\n"
        f"Rutas revisadas:\n - {searched}"
    )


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


def make_square_bounds(bounds: tuple[float, float, float, float], pad: float = 0.08) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds
    width = maxx - minx
    height = maxy - miny
    side = max(width, height)
    side = side * (1 + pad)
    cx = (minx + maxx) / 2
    cy = (miny + maxy) / 2
    half = side / 2
    return (cx - half, cy - half, cx + half, cy + half)


def get_bounds_for_comunas(gdf: gpd.GeoDataFrame, comunas: list[str]) -> tuple[float, float, float, float]:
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
        linewidth=0.15,
        edgecolor="white",
        ax=main_ax,
        legend=False,
        missing_kwds={"color": "#E0E0E0", "label": "Sin datos"},
    )
    main_ax.set_axis_off()
    main_ax.set_aspect("equal")

    for bounds in inset_bounds.values():
        minx, miny, maxx, maxy = bounds
        rect = Rectangle(
            (minx, miny),
            maxx - minx,
            maxy - miny,
            fill=False,
            linewidth=0.6,
            edgecolor="#4D4D4D",
        )
        main_ax.add_patch(rect)

    inset_positions = [
        [0.68, 0.67, 0.28, 0.28],
        [0.68, 0.37, 0.28, 0.28],
        [0.68, 0.07, 0.28, 0.28],
    ]

    for bounds, position in zip(inset_bounds.values(), inset_positions):
        minx, miny, maxx, maxy = bounds
        inset_ax = fig.add_axes(position)
        subset = gdf.cx[minx:maxx, miny:maxy]
        subset.plot(
            column=column,
            cmap=cmap,
            norm=norm,
            linewidth=0.2,
            edgecolor="white",
            ax=inset_ax,
            legend=False,
            missing_kwds={"color": "#E0E0E0"},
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
                linewidth=0.8,
                edgecolor="#4D4D4D",
            )
        )

    cax = fig.add_axes([0.08, 0.025, 0.5, 0.018])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Share", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    script_path = Path(__file__).resolve()
    base_dir = find_project_root(script_path)
    geo_path = base_dir / "comunas_geo" / "comunas.shp"
    if not geo_path.exists():
        raise FileNotFoundError(
            f"No se encontro el shapefile de comunas en: {geo_path}"
        )

    df_candidates = [
        base_dir
        / "data"
        / "df_integrado"
        / "df_integrado_sin_missing_ideologia.csv",
        base_dir / "data" / "df_integrado" / "df_integrado_sin_missing.csv",
        base_dir / "data" / "df_integrado" / "df_integrado.csv",
    ]
    df_path = next((path for path in df_candidates if path.exists()), None)
    if df_path is None:
        pretty_candidates = "\n - ".join(str(path) for path in df_candidates)
        raise FileNotFoundError(
            "No se encontro ningun archivo de df_integrado esperado.\n"
            f"Se buscaron estas rutas:\n - {pretty_candidates}"
        )

    output_dir = base_dir / "Resultados" / "Descriptivos" / "Resultados"
    output_dir.mkdir(parents=True, exist_ok=True)

    gdf = gpd.read_file(geo_path)
    df = pd.read_csv(df_path)

    if "codigo_comuna" not in df.columns:
        raise ValueError("No se encontro la columna 'codigo_comuna' en el df integrado.")

    df = df[df["codigo_comuna"] != 12202].copy()
    df["codigo_comuna"] = pd.to_numeric(df["codigo_comuna"], errors="coerce")
    gdf["cod_comuna"] = pd.to_numeric(gdf["cod_comuna"], errors="coerce")
    gdf["comuna_norm_geo"] = gdf["Comuna"].map(normalize_text)

    df = ensure_shares(df)

    merged = gdf.merge(df, left_on="cod_comuna", right_on="codigo_comuna", how="left")

    sns.set_theme(style="white", context="paper", font="DejaVu Serif")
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

    map_specs = [
        (
            "share_religion_evangelica_o_protestante",
            "03_mapa_share_religion_evangelica_o_protestante.png",
        ),
        (
            "share_validos_kast",
            "03_mapa_share_validos_kast.png",
        ),
        (
            "share_validos_derecha_extrema",
            "03_mapa_share_validos_derecha_extrema.png",
        ),
    ]

    for col, filename in map_specs:
        if col not in merged.columns:
            raise ValueError(f"No se encontro la columna requerida para mapa: {col}.")
        plot_map_with_insets(merged, col, output_dir / filename, inset_bounds, cmap)

    print("Mapas del Paso 3 guardados en:", output_dir)


if __name__ == "__main__":
    main()
