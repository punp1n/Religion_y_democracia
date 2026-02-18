import pandas as pd
import numpy as np
import os
import sys

# Define path
file_path = r"C:\Users\Asvaldebenitom\OneDrive - Instituto Nacional de Estadisticas\Artículos\Religión_y_democracia\data\df_integrado\df_integrado_sin_missing_ideologia.csv"

def inspect_data():
    print("--- INICIO INSPECCIÓN DE DATOS (Gemini) ---")
    if not os.path.exists(file_path):
        print(f"ERROR: Archivo no encontrado en {file_path}")
        return

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"ERROR: No se pudo leer el CSV. Detalles: {e}")
        return

    print(f"Dimensiones del DF: {df.shape}")
    print("-" * 30)

    # Variables de interés
    outcomes = [
        'share_validos_jose_antonio_kast_rist', 
        'share_validos_johannes_kaiser_barents_von_hohenhagen', 
        'share_validos_ideologia_derecha_extrema'
    ]
    predictor_key = 'share_religion_evangelica_o_protestante'
    controls = [
        'anios_escolaridad_promedio_+18', 
        'porcentaje_pobreza_multidimensional_2022', 
        'ruralidad', 
        'inmigrantes_100mil_hab', 
        'porcentaje_pob_ppoo', 
        'denuncias_100mil_hab', 
        'tricel_2025_1v_turnout'
    ]

    all_cols = outcomes + [predictor_key] + controls
    
    # Check existence
    missing_cols = [c for c in all_cols if c not in df.columns]
    if missing_cols:
        print(f"ADVERTENCIA: Faltan las siguientes columnas en el DF: {missing_cols}")
        # Filter existing only for further check
        all_cols = [c for c in all_cols if c in df.columns]
    else:
        print("Todas las variables clave están presentes.")

    print("-" * 30)
    print("Revisión de Nulos (Missing Values) en variables clave:")
    nulls = df[all_cols].isnull().sum()
    if nulls.sum() == 0:
        print("NO se encontraron valores nulos en las variables seleccionadas.")
    else:
        print(nulls[nulls > 0])
    
    print("-" * 30)
    print("Revisión de Rangos [0, 1] para Shares:")
    share_vars = [c for c in all_cols if 'share' in c or 'porcentaje' in c] # Heuristic
    # Manually adding known shares if heuristic misses
    if 'ruralidad' in all_cols: share_vars.append('ruralidad') # Assuming dummy or share? MD says dummy. 
    
    for col in share_vars:
        if col not in df.columns: continue
        if pd.api.types.is_numeric_dtype(df[col]):
            vmin, vmax = df[col].min(), df[col].max()
            in_range = (vmin >= 0) and (vmax <= 1.01) # Tolerance for float errors
            status = "OK" if in_range else f"FUERA DE RANGO ({vmin:.4f}, {vmax:.4f})"
            print(f"{col:<50} : {status}")
        else:
             print(f"{col:<50} : NO NUMÉRICO ({df[col].dtype})")

    print("-" * 30)
    print("Estadísticas Descriptivas:")
    print(df[all_cols].describe().T[['count', 'mean', 'std', 'min', 'max']])

    print("\n--- FIN INSPECCIÓN ---")

if __name__ == "__main__":
    inspect_data()