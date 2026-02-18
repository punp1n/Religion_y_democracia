from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import seaborn as sns


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.replace(0, np.nan)
    result = numerator / denom
    return result.replace([np.inf, -np.inf], np.nan)


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if np.isnan(value):
            return None
    except TypeError:
        pass
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if np.isfinite(value):
        return value
    return None


def normalize_key(value: str) -> str:
    text = str(value).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def find_column_by_norm(df: pd.DataFrame, target_norms: set[str]) -> Optional[str]:
    norm_map = {col: normalize_key(col) for col in df.columns}
    for col, norm in norm_map.items():
        if norm in target_norms:
            return col
    return None


def describe_series(series: pd.Series) -> Dict[str, Any]:
    series = pd.to_numeric(series, errors="coerce")
    desc = {
        "n": int(series.count()),
        "n_missing": int(series.isna().sum()),
        "mean": as_float(series.mean()),
        "median": as_float(series.median()),
        "sd": as_float(series.std(ddof=1)),
        "min": as_float(series.min()),
        "p25": as_float(series.quantile(0.25)),
        "p75": as_float(series.quantile(0.75)),
        "max": as_float(series.max()),
    }
    return desc


def ensure_valid_votes(df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
    if "tricel_2025_1v_votos_validos" not in df.columns:
        total_col = "tricel_2025_1v_total_votacion"
        required = ["Nulos", "Blancos", total_col]
        missing = [col for col in required if col not in df.columns]
        if missing:
            notes.append(
                "No se pudo crear tricel_2025_1v_votos_validos por falta de columnas: "
                + ", ".join(missing)
            )
            return df
        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["tricel_2025_1v_votos_validos"] = (
            df[total_col] - df["Nulos"] - df["Blancos"]
        )
        notes.append("Se creo tricel_2025_1v_votos_validos a partir de total, nulos y blancos.")

    df["tricel_2025_1v_votos_validos"] = pd.to_numeric(
        df["tricel_2025_1v_votos_validos"], errors="coerce"
    )
    return df


def ensure_candidate_shares(df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
    share_vote_map = {
        "share_validos_franco_parisi_fernandez": "FRANCO PARISI FERNANDEZ",
        "share_validos_jeannette_jara_roman": "JEANNETTE JARA ROMAN",
        "share_validos_marco_antonio_enriquez_ominami_gumucio": "MARCO ANTONIO ENRIQUEZ-OMINAMI GUMUCIO",
        "share_validos_johannes_kaiser_barents_von_hohenhagen": "JOHANNES KAISER BARENTS-VON HOHENHAGEN",
        "share_validos_jose_antonio_kast_rist": "JOSE ANTONIO KAST RIST",
        "share_validos_eduardo_antonio_artes_brichetti": "EDUARDO ANTONIO ARTES BRICHETTI",
        "share_validos_evelyn_matthei_fornet": "EVELYN MATTHEI FORNET",
        "share_validos_harold_mayne_nicholls_secul": "HAROLD MAYNE-NICHOLLS SECUL",
    }

    df = ensure_valid_votes(df, notes)
    if "tricel_2025_1v_votos_validos" not in df.columns:
        return df

    for share_col, vote_col in share_vote_map.items():
        if share_col in df.columns:
            df[share_col] = pd.to_numeric(df[share_col], errors="coerce")
            continue
        if vote_col not in df.columns:
            notes.append(f"No se pudo crear {share_col} (falta {vote_col}).")
            continue
        df[vote_col] = pd.to_numeric(df[vote_col], errors="coerce")
        df[share_col] = safe_divide(df[vote_col], df["tricel_2025_1v_votos_validos"])
        notes.append(f"Se creo {share_col} como share sobre votos validos.")

    return df


def compute_religion_shares(df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
    pop15_col = find_column_by_norm(df, {"poblacion_de_15_anos_o_mas", "poblacion_15_anos_o_mas"})
    evangelica_col = find_column_by_norm(df, {"evangelica_o_protestante"})
    catolica_col = find_column_by_norm(df, {"catolica"})
    ninguna_col = find_column_by_norm(df, {"ninguna"})
    no_decl_col = find_column_by_norm(df, {"religion_o_credo_no_declarado"})

    if pop15_col is None:
        notes.append("No se encontro la columna de Poblacion de 15 anos o mas para recalcular shares religiosos.")
        return df

    df[pop15_col] = pd.to_numeric(df[pop15_col], errors="coerce")

    def maybe_compute_share(count_col: Optional[str], share_col: str) -> None:
        if count_col is None:
            return
        df[count_col] = pd.to_numeric(df[count_col], errors="coerce")
        df[share_col] = safe_divide(df[count_col], df[pop15_col])

    maybe_compute_share(evangelica_col, "share_religion_evangelica_o_protestante")
    maybe_compute_share(catolica_col, "share_religion_catolica")
    maybe_compute_share(ninguna_col, "share_religion_ninguna")
    maybe_compute_share(no_decl_col, "share_religion_religion_o_credo_no_declarado")

    if "share_religion_ninguna" in df.columns:
        df["share_religion_ninguna"] = pd.to_numeric(df["share_religion_ninguna"], errors="coerce")

    if "share_religion_religion_o_credo_no_declarado" in df.columns:
        df["share_religion_religion_o_credo_no_declarado"] = pd.to_numeric(
            df["share_religion_religion_o_credo_no_declarado"], errors="coerce"
        )

    if "share_religion_ninguna" in df.columns:
        base = df["share_religion_ninguna"].fillna(0)
        if "share_religion_religion_o_credo_no_declarado" in df.columns:
            base = base + df["share_religion_religion_o_credo_no_declarado"].fillna(0)
        df["share_religiosos_B"] = (1 - base).clip(lower=0, upper=1)
        df["porc_poblacion_religiosa"] = df["share_religiosos_B"]
    else:
        notes.append("No se pudo calcular share_religiosos_B (falta share_religion_ninguna).")

    return df


def build_histogram(series: pd.Series, bins: int = 20) -> Dict[str, Any]:
    series = pd.to_numeric(series, errors="coerce").dropna()
    if series.empty:
        return {"bins": [], "counts": [], "n": 0, "bin_method": "equal_width"}
    counts, bin_edges = np.histogram(series, bins=bins)
    return {
        "bins": [as_float(x) for x in bin_edges.tolist()],
        "counts": counts.tolist(),
        "n": int(series.shape[0]),
        "bin_method": "equal_width",
    }


def find_province_code_column(df: pd.DataFrame) -> str:
    normalized = {col: normalize_key(col) for col in df.columns}
    preferred = {
        "codigo_provincia",
        "cod_provincia",
        "codigo_prov",
        "cod_prov",
        "codprovincia",
    }
    for col, norm in normalized.items():
        if norm in preferred:
            return col
    for col, norm in normalized.items():
        if "provincia" in norm and ("codigo" in norm or norm.startswith("cod")):
            return col
    raise ValueError(
        "No se encontro columna de codigo de provincia. Columnas disponibles: "
        + ", ".join(df.columns)
    )

def find_comuna_code_column(df: pd.DataFrame) -> str:
    normalized = {col: normalize_key(col) for col in df.columns}
    preferred = {
        "cut",
        "cut_x",
        "cut_y",
        "codigo_comuna",
        "codigo_comuna_x",
        "codigo_comuna_y",
        "cod_comuna",
        "cod_comuna_x",
        "cod_comuna_y",
        "cod_com",
        "id_comuna",
        "comuna_id"
    }
    for col, norm in normalized.items():
        if norm in preferred:
            return col
    for col, norm in normalized.items():
        if "comuna" in norm and ("codigo" in norm or norm.startswith("cod") or norm == "cut"):
            return col
    # Retornar CUT por defecto si existe, o el primer match
    if "cut" in df.columns: return "cut"
    if "CUT" in df.columns: return "CUT"
    
    raise ValueError(
        "No se encontro columna de codigo de comuna. Columnas disponibles: "
        + ", ".join(df.columns)
    )


def pick_geo_join_column(gdf: pd.DataFrame, df_codes: pd.Series) -> str:
    df_codes = pd.to_numeric(df_codes, errors="coerce").dropna().unique()
    if df_codes.size == 0:
        raise ValueError("No hay codigos validos para cruzar el shapefile.")

    best_col = None
    best_ratio = 0.0
    for col in gdf.columns:
        if col == "geometry":
            continue
        series = pd.to_numeric(gdf[col], errors="coerce")
        if series.notna().sum() == 0:
            continue
        matches = series.isin(df_codes).sum()
        ratio = matches / series.notna().sum()
        if ratio > best_ratio:
            best_ratio = ratio
            best_col = col

    if best_col is None or best_ratio < 0.4: # Lowered threshold slightly
        # Try finding by name if code fails? No, too risky.
        # Fallback for common names
        for candidate in ["CUT", "cut", "cod_comuna", "COD_COMUNA", "cod_prov", "COD_PROV"]:
            if candidate in gdf.columns:
                 return candidate
        
        raise ValueError(
            "No se pudo detectar columna de enlace en el shapefile. "
            "Columnas disponibles: " + ", ".join(gdf.columns)
        )

    return best_col


def aggregate_province_data(df: pd.DataFrame, prov_col: str, notes: List[str]) -> pd.DataFrame:
    df = df.copy()
    df[prov_col] = pd.to_numeric(df[prov_col], errors="coerce")

    pop15_col = find_column_by_norm(df, {"poblacion_de_15_anos_o_mas", "poblacion_15_anos_o_mas"})
    evangelica_col = find_column_by_norm(df, {"evangelica_o_protestante"})

    df = ensure_valid_votes(df, notes)
    group = df.groupby(prov_col, dropna=True)

    prov = group.size().to_frame("n_comunas")

    if "tricel_2025_1v_votos_validos" in df.columns:
        valid_sum = group["tricel_2025_1v_votos_validos"].sum()
        prov["tricel_2025_1v_votos_validos"] = valid_sum

        candidate_votes = {
            "share_validos_franco_parisi_fernandez": "FRANCO PARISI FERNANDEZ",
            "share_validos_jeannette_jara_roman": "JEANNETTE JARA ROMAN",
            "share_validos_johannes_kaiser_barents_von_hohenhagen": "JOHANNES KAISER BARENTS-VON HOHENHAGEN",
            "share_validos_jose_antonio_kast_rist": "JOSE ANTONIO KAST RIST",
            "share_validos_evelyn_matthei_fornet": "EVELYN MATTHEI FORNET",
        }
        for share_col, vote_col in candidate_votes.items():
            if vote_col in df.columns:
                prov[share_col] = safe_divide(group[vote_col].sum(), valid_sum)

    if pop15_col and evangelica_col:
        df[pop15_col] = pd.to_numeric(df[pop15_col], errors="coerce")
        df[evangelica_col] = pd.to_numeric(df[evangelica_col], errors="coerce")
        prov["poblacion_15_mas"] = group[pop15_col].sum()
        prov["evangelica_total"] = group[evangelica_col].sum()
        prov["share_religion_evangelica_o_protestante"] = safe_divide(
            prov["evangelica_total"], prov["poblacion_15_mas"]
        )
    else:
        notes.append(
            "No se pudo calcular % evangelica provincial (faltan columnas de conteo o poblacion 15+)."
        )

    name_col = "Nombre Provincia" if "Nombre Provincia" in df.columns else None
    if name_col:
        prov_names = group[name_col].first()
        prov["nombre_provincia"] = prov_names

    prov = prov.reset_index()
    return prov


def pad_bounds(bounds: tuple[float, float, float, float], pad: float = 0.02) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds
    dx = (maxx - minx) * pad
    dy = (maxy - miny) * pad
    return (minx - dx, miny - dy, maxx + dx, maxy + dy)


def centered_square_bounds(
    bounds: tuple[float, float, float, float], pad: float = 0.25
) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds
    width = max(maxx - minx, 1e-9)
    height = max(maxy - miny, 1e-9)
    half_span = max(width, height) / 2
    half_span = half_span * (1 + max(pad, 0))
    cx = (minx + maxx) / 2
    cy = (miny + maxy) / 2
    return (cx - half_span, cy - half_span, cx + half_span, cy + half_span)


def select_primary_island_geometry(
    gdf_subset: pd.DataFrame,
    target_lonlat: tuple[float, float] | None = None,
) -> pd.DataFrame:
    if gdf_subset.empty:
        return gdf_subset

    try:
        gdf_parts = gdf_subset.explode(index_parts=False).copy()
    except Exception:
        gdf_parts = gdf_subset.copy()

    if "geometry" not in gdf_parts.columns:
        return gdf_subset

    # Force unique index after explode so idxmin/idxmax returns one row.
    gdf_parts = gdf_parts.reset_index(drop=True)
    gdf_parts = gdf_parts[gdf_parts.geometry.notna()].copy()
    if gdf_parts.empty:
        return gdf_subset.iloc[0:0].copy()

    if target_lonlat is not None:
        try:
            import geopandas as gpd
            from shapely.geometry import Point

            target_point = Point(target_lonlat[0], target_lonlat[1])
            crs = getattr(gdf_parts, "crs", None)
            if crs is not None:
                target_point = gpd.GeoSeries([target_point], crs="EPSG:4326").to_crs(crs).iloc[0]
            distances = gdf_parts.geometry.centroid.distance(target_point)
            if distances.notna().any():
                return gdf_parts.loc[[distances.idxmin()]].copy()
        except Exception:
            pass

    areas = gdf_parts.geometry.area
    if areas.notna().any():
        return gdf_parts.loc[[areas.idxmax()]].copy()
    return gdf_parts.iloc[[0]].copy()


def subset_region(
    gdf: pd.DataFrame,
    region_code: int,
    region_name_patterns: Sequence[str],
    fallback_prov_codes: Sequence[int],
) -> pd.DataFrame:
    region_subset = gdf.iloc[0:0].copy()

    region_col = find_column_by_norm(
        gdf, {"codregion", "codigo_region", "region", "nom_region"}
    )
    if region_col is not None:
        region_num = pd.to_numeric(gdf[region_col], errors="coerce")
        if region_num.notna().any():
            region_subset = gdf[region_num.eq(region_code)].copy()
            if not region_subset.empty:
                return region_subset

        region_txt = gdf[region_col].astype(str).map(normalize_key)
        pattern = "|".join(region_name_patterns)
        region_subset = gdf[region_txt.str.contains(pattern, na=False, regex=True)].copy()
        if not region_subset.empty:
            return region_subset

    if fallback_prov_codes:
        if prov_col_name := find_column_by_norm(
            gdf,
            {
                "codigo_provincia",
                "cod_provincia",
                "codigo_prov",
                "cod_prov",
                "codprovincia",
            },
        ):
            prov_codes = pd.to_numeric(gdf[prov_col_name], errors="coerce")
            if prov_codes.notna().any():
                region_subset = gdf[prov_codes.isin(fallback_prov_codes)].copy()
                if not region_subset.empty:
                    return region_subset
                region_subset = gdf[(prov_codes // 10).eq(region_code)].copy()
                if not region_subset.empty:
                    return region_subset

    try:
        com_col = find_comuna_code_column(gdf)
    except ValueError:
        com_col = None
    if com_col is not None:
        com_codes = pd.to_numeric(gdf[com_col], errors="coerce")
        region_from_com = com_codes // 1000
        region_subset = gdf[region_from_com.eq(region_code)].copy()
        if not region_subset.empty:
            return region_subset

    return region_subset


def add_map_to_inset_arrow(
    fig: plt.Figure,
    ax_main: plt.Axes,
    ax_inset: plt.Axes,
    source_xy: tuple[float, float],
    target_xy_axes: tuple[float, float],
) -> None:
    connector = ConnectionPatch(
        xyA=source_xy,
        coordsA=ax_main.transData,
        xyB=target_xy_axes,
        coordsB=ax_inset.transAxes,
        arrowstyle="->",
        mutation_scale=12,
        linewidth=1.2,
        color="#444444",
        zorder=8,
    )
    fig.add_artist(connector)


def split_island_geometries(
    gdf: pd.DataFrame, notes: List[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        # Avoid explode if possible to keep data structure simple, but needed for multipolygons
        gdf_exploded = gdf.explode(index_parts=False)
    except Exception:
        return gdf, gdf.iloc[0:0].copy()

    if "geometry" not in gdf_exploded.columns:
        return gdf, gdf.iloc[0:0].copy()

    centroids = gdf_exploded.geometry.centroid
    if centroids.isna().any():
        return gdf, gdf.iloc[0:0].copy()

    # Use a robust outlier cutoff + explicit masks for known island communes.
    q1 = centroids.x.quantile(0.25)
    q3 = centroids.x.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr

    island_mask = centroids.x < lower

    # Force include known islands even when geometry distribution changes.
    code_col = find_column_by_norm(
        gdf_exploded, {"cod_comuna", "codigo_comuna", "cut", "id_comuna", "cod_com"}
    )
    forced_island_mask = pd.Series(False, index=gdf_exploded.index)
    if code_col is not None:
        code_values = pd.to_numeric(gdf_exploded[code_col], errors="coerce")
        forced_island_mask = forced_island_mask | code_values.isin([5201, 5104])

    name_cols = [
        c
        for c in gdf_exploded.columns
        if c != "geometry" and ("comuna" in c.lower() or "nombre" in c.lower() or "nom" in c.lower())
    ]
    for name_col in name_cols:
        normalized = gdf_exploded[name_col].astype(str).map(normalize_key)
        forced_island_mask = forced_island_mask | normalized.str.contains(
            r"isla_de_pascua|rapa_nui|juan_fernandez", na=False, regex=True
        )

    island_mask = island_mask | forced_island_mask

    gdf_islands = gdf_exploded[island_mask].copy()
    gdf_main = gdf_exploded[~island_mask].copy()

    if gdf_main.empty:
        notes.append("El filtro de islas dejó el continente vacío; se mantiene todo en el mapa principal.")
        return gdf, gdf.iloc[0:0].copy()

    return gdf_main, gdf_islands


def split_island_groups(gdf_islands: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if gdf_islands.empty:
        return gdf_islands, gdf_islands

    easter_mask = pd.Series(False, index=gdf_islands.index)
    juan_mask = pd.Series(False, index=gdf_islands.index)

    code_col = find_column_by_norm(
        gdf_islands, {"cod_comuna", "codigo_comuna", "cut", "id_comuna", "cod_com"}
    )
    if code_col is not None:
        code_values = pd.to_numeric(gdf_islands[code_col], errors="coerce")
        easter_mask = easter_mask | code_values.eq(5201)
        juan_mask = juan_mask | code_values.eq(5104)

    name_cols = [
        c
        for c in gdf_islands.columns
        if c != "geometry" and ("comuna" in c.lower() or "nombre" in c.lower() or "nom" in c.lower())
    ]
    for name_col in name_cols:
        normalized = gdf_islands[name_col].astype(str).map(normalize_key)
        easter_mask = easter_mask | normalized.str.contains(
            r"isla_de_pascua|rapa_nui", na=False, regex=True
        )
        juan_mask = juan_mask | normalized.str.contains(
            r"juan_fernandez", na=False, regex=True
        )

    easter = gdf_islands[easter_mask].copy()
    juan = gdf_islands[juan_mask & ~easter_mask].copy()
    easter = select_primary_island_geometry(easter, target_lonlat=(-109.3497, -27.1127))
    juan = select_primary_island_geometry(juan, target_lonlat=(-78.8484, -33.6416))
    if not easter.empty or not juan.empty:
        return easter, juan

    # Geometry fallback when names/codes are not available.
    centroids = gdf_islands.geometry.centroid
    if centroids.empty:
        return gdf_islands.iloc[0:0], gdf_islands.iloc[0:0]

    min_x = centroids.x.min()
    if (centroids.x.max() - min_x) > (centroids.x.std()):
        split_val = (centroids.x.min() + centroids.x.max()) / 2
        easter = gdf_islands[centroids.x < split_val].copy()
        juan = gdf_islands[centroids.x >= split_val].copy()
        easter = select_primary_island_geometry(easter)
        juan = select_primary_island_geometry(juan)
        return easter, juan

    return select_primary_island_geometry(gdf_islands), gdf_islands.iloc[0:0]


def plot_geo_inset(
    ax: plt.Axes,
    gdf_subset: pd.DataFrame,
    column: str,
    cmap,
    norm,
    title: str,
) -> bool:
    if gdf_subset.empty:
        ax.set_axis_off()
        return False

    data_values = pd.to_numeric(gdf_subset[column], errors="coerce")
    has_data = data_values.notna().any()

    if has_data:
        gdf_subset.plot(
            column=column,
            cmap=cmap,
            norm=norm,
            linewidth=0.5,
            edgecolor="#333333",
            ax=ax,
            missing_kwds={"color": "#F1F1F1"},
        )
    else:
        gdf_subset.plot(
            color="#F1F1F1",
            linewidth=0.7,
            edgecolor="#333333",
            ax=ax,
        )
        ax.text(
            0.5,
            0.04,
            "Sin dato",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#444444",
        )

    inset_bounds = centered_square_bounds(gdf_subset.total_bounds, 0.30)
    ax.set_xlim(inset_bounds[0], inset_bounds[2])
    ax.set_ylim(inset_bounds[1], inset_bounds[3])
    ax.set_aspect("equal")
    ax.set_anchor("C")
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, pad=3)
    ax.add_patch(
        mpatches.Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            linewidth=1.1,
            edgecolor="#333333",
            facecolor="none",
        )
    )
    return True


def plot_map_chile_consolidated(
    gdf_main: pd.DataFrame,
    gdf_islands: pd.DataFrame,
    column: str,
    output_path: Path,
    label: str,
    cmap,
    prov_col_name: str,
) -> None:
    values = gdf_main[column].dropna()
    if values.empty:
        return
    vmin = 0.0
    vmax = float(values.max())
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    norm = plt.Normalize(vmin=vmin, vmax=vmax, clip=True)

    # Reproject to Web Mercator for better shape
    try:
        gdf_main = gdf_main.to_crs(epsg=3857)
        if not gdf_islands.empty:
            gdf_islands = gdf_islands.to_crs(epsg=3857)
    except Exception:
        pass

    # Main map centered; detailed insets on both sides.
    fig = plt.figure(figsize=(11, 14))
    ax = fig.add_axes([0.21, 0.08, 0.58, 0.86])

    gdf_main.plot(
        column=column,
        cmap=cmap,
        norm=norm,
        linewidth=0.2,
        edgecolor="#222222",
        ax=ax,
        legend=False,
        missing_kwds={"color": "#EEEEEE", "label": "Sin datos"},
    )
    
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_anchor("C")
    
    # Adjust mainland limits to remove whitespace
    bounds = pad_bounds(gdf_main.total_bounds, 0.01)
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])

    # Insets: RM and Biobío as primary side panels.
    easter, juan = split_island_groups(gdf_islands)
    ax_rm = fig.add_axes([0.015, 0.50, 0.19, 0.36])
    gdf_rm = subset_region(
        gdf_main,
        region_code=13,
        region_name_patterns=["metropolitana", "metropolitana_de_santiago"],
        fallback_prov_codes=[131, 132, 133, 134, 135, 136],
    )
    has_rm = plot_geo_inset(ax_rm, gdf_rm, column, cmap, norm, "Región Metropolitana")
    if not has_rm:
        ax_rm.set_visible(False)

    ax_biobio = fig.add_axes([0.795, 0.50, 0.19, 0.36])
    gdf_biobio = subset_region(
        gdf_main,
        region_code=8,
        region_name_patterns=["biobio", "bio_bio", "del_biobio"],
        fallback_prov_codes=[81, 82, 83, 84],
    )
    has_biobio = plot_geo_inset(
        ax_biobio,
        gdf_biobio,
        column,
        cmap,
        norm,
        "Región del Biobío (VIII)",
    )
    if not has_biobio:
        ax_biobio.set_visible(False)

    # Islands are shown as secondary, smaller boxes at the bottom.
    ax_easter = fig.add_axes([0.03, 0.20, 0.12, 0.14])
    has_easter = plot_geo_inset(ax_easter, easter, column, cmap, norm, "Isla de Pascua")
    if not has_easter:
        ax_easter.set_visible(False)

    ax_juan = fig.add_axes([0.85, 0.20, 0.12, 0.14])
    has_juan = plot_geo_inset(ax_juan, juan, column, cmap, norm, "Juan Fernández")
    if not has_juan:
        ax_juan.set_visible(False)

    # Arrows from continental map to regional zoom panels.
    if has_rm and not gdf_rm.empty:
        try:
            rm_geom = gdf_rm.geometry.union_all()
        except Exception:
            rm_geom = gdf_rm.geometry.unary_union
        rm_centroid = rm_geom.centroid
        add_map_to_inset_arrow(fig, ax, ax_rm, (rm_centroid.x, rm_centroid.y), (1.0, 0.62))

    if has_biobio and not gdf_biobio.empty:
        try:
            biobio_geom = gdf_biobio.geometry.union_all()
        except Exception:
            biobio_geom = gdf_biobio.geometry.unary_union
        biobio_centroid = biobio_geom.centroid
        add_map_to_inset_arrow(fig, ax, ax_biobio, (biobio_centroid.x, biobio_centroid.y), (0.0, 0.62))

    # North Arrow (Top Right)
    x, y = 0.95, 0.95
    arrow_len = 0.05
    ax.annotate(
        '', xy=(x, y), xytext=(x, y - arrow_len),
        arrowprops=dict(facecolor='black', width=1, headwidth=5, headlength=5),
        xycoords=ax.transAxes
    )
    ax.text(x, y + 0.01, 'N', ha='center', va='bottom', fontsize=10, transform=ax.transAxes)

    # Colorbar
    cax = fig.add_axes([0.36, 0.045, 0.28, 0.03])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    value_span = vmax - vmin
    decimals = 0 if value_span >= 20 else 1 if value_span >= 5 else 2
    cbar.set_ticks(np.linspace(vmin, vmax, 6))
    cbar.ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    cbar.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.{decimals}f}%"))
    cbar.set_label(label, fontsize=10, labelpad=4)
    cbar.ax.tick_params(labelsize=9, pad=2)
    cbar.outline.set_linewidth(1.0)
    cbar.outline.set_edgecolor("#222222")
    cbar.ax.set_facecolor("#FAFAFA")

    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_maps(
    df: pd.DataFrame,
    prov_col_in_df: str,
    figures_dir: Path,
    base_dir: Path,
    notes: List[str],
) -> List[Path]:
    try:
        import geopandas as gpd
    except ImportError:
        notes.append("No se pudo generar mapas (geopandas no disponible).")
        return []

    # Paths
    prov_shp_path = base_dir / "provincias_geo" / "Provincias.shp"
    comu_shp_path = base_dir / "comunas_geo" / "comunas.shp"

    generated: List[Path] = []
    
    # Config for maps
    label_map = {
        "share_religion_evangelica_o_protestante": "Población Evangélica (%)",
        "share_religion_catolica": "Población Católica (%)",
        "share_validos_jose_antonio_kast_rist": "Votos Kast (%)",
        "share_validos_jeannette_jara_roman": "Votos Jara (%)",
        "share_validos_franco_parisi_fernandez": "Votos Parisi (%)",
        "share_validos_johannes_kaiser_barents_von_hohenhagen": "Votos Kaiser (%)",
        "share_validos_evelyn_matthei_fornet": "Votos Matthei (%)",
    }
    
    sns.set_theme(style="white", context="paper", font="DejaVu Serif")
    # Keep the same yellow-orange-red family, but with finer gradation.
    base_colors = sns.color_palette("YlOrRd", n_colors=12)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "YlOrRd_smooth", base_colors, N=1024
    )

    # ----------------------------------------------------
    # 1. Mapas Nivel Comuna
    # ----------------------------------------------------
    comuna_vars = [
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_validos_jeannette_jara_roman",
        "share_validos_jose_antonio_kast_rist",
        "share_validos_johannes_kaiser_barents_von_hohenhagen"
    ]
    
    if comu_shp_path.exists():
        try:
            gdf_com = gpd.read_file(comu_shp_path)
            
            # Find join column
            com_col_in_df = find_comuna_code_column(df)
            join_col = pick_geo_join_column(gdf_com, df[com_col_in_df])
            
            # Merge
            df[com_col_in_df] = pd.to_numeric(df[com_col_in_df], errors="coerce")
            
            merged_com = gdf_com.merge(df, left_on=join_col, right_on=com_col_in_df, how="left")
            
            # Split once if possible, but data changes per column (missing values)
            # Actually geometry split relies on geometry only.
            gdf_main, gdf_islands = split_island_geometries(merged_com, notes)
            
            for col in comuna_vars:
                if col not in merged_com.columns:
                    continue
                
                merged_com[col] = pd.to_numeric(merged_com[col], errors="coerce") * 100
                
                # We need to update gdf_main and gdf_islands with new data column values
                # Just use merged_com reference if plot function takes the dataframe.
                # The plot function takes gdf_main and gdf_islands which are subsets.
                # We need to ensure the column is in them.
                gdf_main[col] = merged_com.loc[gdf_main.index, col]
                if not gdf_islands.empty:
                    gdf_islands[col] = merged_com.loc[gdf_islands.index, col]
                
                path_out = figures_dir / f"03_mapa_comuna_{col}_ncs_gpt.png"
                # Simplify filename for candidates
                if "kast" in col:
                     path_out = figures_dir / "03_mapa_comuna_kast_ncs_gpt.png"
                elif "kaiser" in col:
                     path_out = figures_dir / "03_mapa_comuna_kaiser_ncs_gpt.png"
                elif "jara" in col:
                     path_out = figures_dir / "03_mapa_comuna_jara_ncs_gpt.png"
                elif "evangelica" in col:
                     path_out = figures_dir / "03_mapa_comuna_evangelica_ncs_gpt.png"
                elif "catolica" in col:
                     path_out = figures_dir / "03_mapa_comuna_catolica_ncs_gpt.png"
                     
                plot_map_chile_consolidated(
                    gdf_main, gdf_islands, col, path_out, 
                    label_map.get(col, "Porcentaje"), cmap, prov_col_in_df
                )
                generated.append(path_out)
            
        except Exception as e:
            notes.append(f"Error generando mapas comunales: {e}")

    # ----------------------------------------------------
    # 2. Mapas Candidatos (Nivel Provincia) - Resto o todos
    # ----------------------------------------------------
    if prov_shp_path.exists():
        try:
            gdf_prov = gpd.read_file(prov_shp_path)
            prov_df = aggregate_province_data(df, prov_col_in_df, notes)
            
            join_col_prov = pick_geo_join_column(gdf_prov, prov_df[prov_col_in_df])
            merged_prov = gdf_prov.merge(prov_df, left_on=join_col_prov, right_on=prov_col_in_df, how="left")
            
            gdf_main_p, gdf_islands_p = split_island_geometries(merged_prov, notes)
            
            candidate_cols = [
                "share_validos_jose_antonio_kast_rist",
                "share_validos_jeannette_jara_roman",
                "share_validos_franco_parisi_fernandez",
                "share_validos_johannes_kaiser_barents_von_hohenhagen",
                "share_validos_evelyn_matthei_fornet",
            ]

            for col in candidate_cols:
                # Skip if we already did it at comuna level? 
                # User asked to ADD to comuna level. Didn't say remove province.
                # Usually keeping both is fine, or maybe redundant.
                # I'll generate province maps too, they are useful for overview.
                
                if col not in merged_prov.columns:
                    continue
                merged_prov[col] = pd.to_numeric(merged_prov[col], errors="coerce") * 100
                label = label_map.get(col, "Porcentaje")
                filename = f"03_mapa_prov_{col}_ncs_gpt.png"
                path = figures_dir / filename
                
                plot_map_chile_consolidated(
                    gdf_main_p, gdf_islands_p, col, path, 
                    label, cmap, prov_col_in_df
                )
                generated.append(path)
        except Exception as e:
            notes.append(f"Error generando mapas provinciales: {e}")

    return generated


def make_hist_label(column: str) -> str:
    label_map = {
        "share_religion_evangelica_o_protestante": "Porcentaje de población evangélica",
        "share_validos_franco_parisi_fernandez": "Porcentaje de Parisi (votos válidos)",
        "share_validos_jeannette_jara_roman": "Porcentaje de Jara (votos válidos)",
        "share_validos_marco_antonio_enriquez_ominami_gumucio": "Porcentaje de MEO (votos válidos)",
        "share_validos_johannes_kaiser_barents_von_hohenhagen": "Porcentaje de Kaiser (votos válidos)",
        "share_validos_jose_antonio_kast_rist": "Porcentaje de Kast (votos válidos)",
        "share_validos_eduardo_antonio_artes_brichetti": "Porcentaje de Artes (votos válidos)",
        "share_validos_evelyn_matthei_fornet": "Porcentaje de Matthei (votos válidos)",
        "share_validos_harold_mayne_nicholls_secul": "Porcentaje de Mayne-Nicholls (votos válidos)",
    }
    return label_map.get(column, column)


def select_label_indices(data: pd.DataFrame, x_col: str, y_col: str, n: int = 2) -> List[int]:
    label_indices = set()
    label_indices.update(data.nlargest(n, y_col).index)
    label_indices.update(data.nsmallest(n, y_col).index)
    label_indices.update(data.nlargest(n, x_col).index)
    return list(label_indices)


def place_labels(
    ax: plt.Axes,
    data: pd.DataFrame,
    label_indices: Sequence[int],
    label_col: str,
    x_col: str,
    y_col: str,
) -> None:
    if not label_indices:
        return
    offsets = [
        (4, 4),
        (4, -4),
        (-4, 4),
        (-4, -4),
        (8, 0),
        (0, 8),
        (-8, 0),
        (0, -8),
        (12, 6),
        (-12, 6),
        (6, 12),
        (-6, 12),
    ]

    for idx, offset in zip(label_indices, offsets * ((len(label_indices) // len(offsets)) + 1)):
        row = data.loc[idx]
        label = str(row[label_col])
        ax.annotate(
            label,
            xy=(row[x_col], row[y_col]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7,
            color="#333333",
        )


def plot_scatter_grid_evangelica(
    df: pd.DataFrame,
    label_col: str,
    output_path: Path,
    notes: List[str],
) -> bool:
    if label_col not in df.columns:
        notes.append("No se encontraron nombres de comuna para etiquetar scatter plots.")
        return False

    x_col = "share_religion_evangelica_o_protestante"
    x_label = "Porcentaje de población evangélica"
    if x_col not in df.columns:
        notes.append("No se genero el scatter grid (falta % evangélica).")
        return False

    candidates = [
        ("share_validos_jose_antonio_kast_rist", "Porcentaje de Kast (votos válidos)"),
        ("share_validos_johannes_kaiser_barents_von_hohenhagen", "Porcentaje de Kaiser (votos válidos)"),
        ("share_validos_evelyn_matthei_fornet", "Porcentaje de Matthei (votos válidos)"),
        ("share_validos_franco_parisi_fernandez", "Porcentaje de Parisi (votos válidos)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True)
    plotted_any = False

    for ax, (y_col, y_label) in zip(axes.flat, candidates):
        if y_col not in df.columns:
            ax.set_axis_off()
            continue
        data = df[[x_col, y_col, label_col]].copy()
        data[x_col] = pd.to_numeric(data[x_col], errors="coerce") * 100
        data[y_col] = pd.to_numeric(data[y_col], errors="coerce") * 100
        data = data.dropna()
        if data.empty:
            ax.set_axis_off()
            continue
        plotted_any = True

        sns.regplot(
            data=data,
            x=x_col,
            y=y_col,
            scatter_kws={"s": 20, "alpha": 0.7, "color": "#4C72B0"},
            line_kws={"color": "#DD8452", "linewidth": 1.5},
            ax=ax,
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

        label_indices = select_label_indices(data, x_col, y_col)
        place_labels(ax, data, label_indices, label_col, x_col, y_col)

    plt.tight_layout()
    if plotted_any:
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return True
    plt.close(fig)
    notes.append("No se genero el scatter grid (sin datos disponibles).")
    return False


def cleanup_old_figures(figures_dir: Path, keep_files: set[Path], patterns: Sequence[str]) -> None:
    for pattern in patterns:
        for path in figures_dir.glob(pattern):
            if path not in keep_files and path.is_file():
                path.unlink()


def main() -> None:
    base_dir = Path(__file__).resolve().parents[3]
    input_path = base_dir / "data" / "df_integrado" / "df_integrado_sin_missing_ideologia.csv"
    if not input_path.exists():
        input_path = base_dir / "data" / "df_integrado" / "df_integrado_sin_missing.csv"
    if not input_path.exists():
        input_path = base_dir / "data" / "df_integrado" / "df_integrado.csv"

    if not input_path.exists():
        raise FileNotFoundError("No se encontro el archivo de datos df_integrado.")

    results_dir = base_dir / "Resultados" / "Descriptivos" / "Resultados"
    figures_dir = base_dir / "Resultados" / "Descriptivos" / "Figuras"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    output_path = results_dir / "02_descriptivos_gpt.json"
    corr_pearson_path = results_dir / "02_correlaciones_pearson_gpt.csv"
    corr_spearman_path = results_dir / "02_correlaciones_spearman_gpt.csv"

    notes: List[str] = []
    df = pd.read_csv(input_path)

    df = ensure_candidate_shares(df, notes)
    df = compute_religion_shares(df, notes)

    candidate_share_cols = [
        "share_validos_franco_parisi_fernandez",
        "share_validos_jeannette_jara_roman",
        "share_validos_marco_antonio_enriquez_ominami_gumucio",
        "share_validos_johannes_kaiser_barents_von_hohenhagen",
        "share_validos_jose_antonio_kast_rist",
        "share_validos_eduardo_antonio_artes_brichetti",
        "share_validos_evelyn_matthei_fornet",
        "share_validos_harold_mayne_nicholls_secul",
    ]

    religion_cols = [
        "porc_poblacion_religiosa",
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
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

    all_expected = candidate_share_cols + religion_cols + control_cols
    available = [col for col in all_expected if col in df.columns]
    missing = [col for col in all_expected if col not in df.columns]

    descriptives: Dict[str, Dict[str, Any]] = {}
    for col in available:
        descriptives[col] = describe_series(df[col])

    hist_vars = ["share_religion_evangelica_o_protestante"] + candidate_share_cols
    distributions: Dict[str, Dict[str, Any]] = {}

    sns.set_theme(style="whitegrid", context="paper", font="DejaVu Serif")
    plt.rcParams["figure.dpi"] = 150

    generated_files: set[Path] = set()
    cleanup_patterns: List[str] = []

    hist_generated = False
    for col in hist_vars:
        if col not in df.columns:
            notes.append(f"No se genero histograma para {col} (columna no disponible).")
            continue
        series_pct = pd.to_numeric(df[col], errors="coerce") * 100
        distributions[col] = build_histogram(series_pct, bins=20)
        series_pct = series_pct.dropna()
        if series_pct.empty:
            continue
        plt.figure(figsize=(7, 4.5))
        sns.histplot(series_pct, bins=20, color="#4C72B0", edgecolor="white")
        plt.xlabel(make_hist_label(col))
        plt.ylabel("Frecuencia de comunas")
        plt.tight_layout()
        hist_path = figures_dir / f"02_hist_{col}_gpt.png"
        plt.savefig(hist_path)
        plt.close()
        generated_files.add(hist_path)
        hist_generated = True

    if hist_generated:
        cleanup_patterns.append("02_hist_*_gpt.png")

    scatter_path = figures_dir / "02_scatter_grid_2x2_evangelica_gpt.png"
    scatter_generated = plot_scatter_grid_evangelica(df, "Nombre Comuna", scatter_path, notes)
    if scatter_generated:
        generated_files.add(scatter_path)
        cleanup_patterns.append("02_scatter_*_gpt.png")

    # Correlaciones (Pearson y Spearman)
    corr_vars = [
        "share_validos_jose_antonio_kast_rist",
        "share_validos_johannes_kaiser_barents_von_hohenhagen",
        "share_validos_evelyn_matthei_fornet",
        "porc_poblacion_religiosa",
        "share_religion_evangelica_o_protestante",
        "share_religion_catolica",
        "share_religion_ninguna",
    ] + control_cols
    corr_vars = [col for col in corr_vars if col in df.columns]

    corr_df = df[corr_vars].apply(pd.to_numeric, errors="coerce")
    pearson = corr_df.corr(method="pearson")
    spearman = corr_df.corr(method="spearman")

    pearson.to_csv(corr_pearson_path)
    spearman.to_csv(corr_spearman_path)

    # Heatmap Spearman (variables principales + Kast/Kaiser/Matthei)
    heatmap_vars = corr_vars
    if heatmap_vars:
        label_map = {
            "share_validos_jose_antonio_kast_rist": "Kast",
            "share_validos_johannes_kaiser_barents_von_hohenhagen": "Kaiser",
            "share_validos_evelyn_matthei_fornet": "Matthei",
            "porc_poblacion_religiosa": "Pob. religiosa",
            "share_religion_evangelica_o_protestante": "% evangélica",
            "share_religion_catolica": "% católica",
            "share_religion_ninguna": "% ninguna",
            "anios_escolaridad_promedio_+18": "Escolaridad",
            "porcentaje_pobreza_multidimensional_2022": "% pobreza",
            "ruralidad": "Ruralidad",
            "inmigrantes_100mil_hab": "Migrantes 100k",
            "porcentaje_pob_ppoo": "% pueblos origin.",
            "denuncias_100mil_hab": "Denuncias 100k",
            "tricel_2025_1v_turnout": "Turnout",
        }
        heatmap_df = spearman.loc[heatmap_vars, heatmap_vars].copy()
        heatmap_df = heatmap_df.rename(index=label_map, columns=label_map)
        r2_df = (heatmap_df**2).round(1)

        plt.figure(figsize=(9, 8))
        sns.heatmap(
            heatmap_df,
            cmap="vlag",
            center=0,
            annot=r2_df,
            fmt=".1f",
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": "Spearman (r)"},
        )
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        heatmap_path = figures_dir / "02_heatmap_spearman_gpt.png"
        plt.savefig(heatmap_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        generated_files.add(heatmap_path)
        cleanup_patterns.append("02_heatmap_*_gpt.png")

        # Heatmap adicional: correlaciones de religión católica con todas las variables.
        if "share_religion_catolica" in spearman.index:
            catolica_vector = spearman.loc[["share_religion_catolica"], heatmap_vars].copy()
            catolica_vector = catolica_vector.rename(index=label_map, columns=label_map)

            plt.figure(figsize=(max(8, 0.42 * catolica_vector.shape[1]), 2.6))
            sns.heatmap(
                catolica_vector,
                cmap="vlag",
                center=0,
                annot=catolica_vector.round(2),
                fmt=".2f",
                linewidths=0.5,
                linecolor="white",
                cbar_kws={"label": "Spearman (r)"},
            )
            plt.xticks(rotation=45, ha="right")
            plt.yticks(rotation=0)
            plt.tight_layout()
            heatmap_catolica_path = figures_dir / "02_heatmap_catolica_gpt.png"
            plt.savefig(heatmap_catolica_path, dpi=300, bbox_inches="tight", facecolor="white")
            plt.close()
            generated_files.add(heatmap_catolica_path)

    # Mapas
    try:
        prov_col = find_province_code_column(df)
        map_files = generate_maps(df, prov_col, figures_dir, base_dir, notes)
        if map_files:
            generated_files.update(map_files)
            cleanup_patterns.append("03_mapa_*_gpt.png")
            # Also cleanup comuna map
            cleanup_patterns.append("03_mapa_comuna_*_gpt.png")
    except ValueError as exc:
        notes.append(str(exc))

    # Resumen provincial para JSON
    provincial_summary: List[Dict[str, Any]] = []
    try:
        prov_col = find_province_code_column(df)
        prov_df = aggregate_province_data(df, prov_col, notes)
        for _, row in prov_df.iterrows():
            entry = {
                "codigo_provincia": int(row[prov_col]) if pd.notna(row[prov_col]) else None,
                "nombre_provincia": row.get("nombre_provincia"),
                "n_comunas": int(row.get("n_comunas", 0)),
            }
            if "share_religion_evangelica_o_protestante" in row:
                entry["porcentaje_poblacion_evangelica"] = as_float(row["share_religion_evangelica_o_protestante"] * 100)
            candidate_labels = {
                "share_validos_jose_antonio_kast_rist": "kast",
                "share_validos_johannes_kaiser_barents_von_hohenhagen": "kaiser",
                "share_validos_jeannette_jara_roman": "jara",
                "share_validos_franco_parisi_fernandez": "parisi",
                "share_validos_evelyn_matthei_fornet": "matthei",
            }
            for col, label in candidate_labels.items():
                if col in row:
                    entry[f"porcentaje_{label}"] = as_float(row[col] * 100)
            provincial_summary.append(entry)
    except ValueError as exc:
        notes.append(str(exc))

    output: Dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_file": str(input_path),
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
            "notes": notes,
        },
        "variables": {
            "candidates": candidate_share_cols,
            "religion": religion_cols,
            "controls": control_cols,
            "available": available,
            "missing": missing,
            "correlation_variables": corr_vars,
        },
        "descriptives": descriptives,
        "distributions": distributions,
        "correlations": {
            "pearson": pearson.round(4).to_dict(),
            "spearman": spearman.round(4).to_dict(),
        },
        "provincial_summary": provincial_summary,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    if cleanup_patterns:
        cleanup_old_figures(figures_dir, generated_files, cleanup_patterns)

    print(f"JSON descriptivo guardado en: {output_path}")
    print(f"Correlaciones guardadas en: {corr_pearson_path} y {corr_spearman_path}")
    print(f"Figuras guardadas en: {figures_dir}")


if __name__ == "__main__":
    main()
