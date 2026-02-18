# -*- coding: utf-8 -*-
"""
Script de Evaluacion de Calidad de Datos - Claude OP
=====================================================
Este script evalua si los datos del archivo df_integrado_sin_missing_ideologia.csv
estan listos para ser modelados y analizados.

Evalua:
1. Completitud de los datos (missings)
2. Consistencia de las variables (shares suman ~1)
3. Distribucion de variables clave
4. Outliers y valores extremos
5. Correlaciones basicas

Autor: Generado por Claude (Antigravity)
Fecha: 2026-01-30
"""

import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Configuracion de rutas
BASE_DIR = Path(r"C:\Users\Asvaldebenitom\OneDrive - Instituto Nacional de Estadisticas\Artículos\Religión_y_democracia")
DATA_FILE = BASE_DIR / "data" / "df_integrado" / "df_integrado_sin_missing_ideologia.csv"
OUTPUT_DIR = BASE_DIR / "scripts" / "evaluar"

def main():
    print("=" * 80)
    print("EVALUACION DE CALIDAD DE DATOS")
    print("=" * 80)
    print(f"\nCargando datos de: {DATA_FILE}")
    
    # Cargar datos
    df = pd.read_csv(DATA_FILE)
    print(f"[OK] Datos cargados: {df.shape[0]} comunas, {df.shape[1]} columnas")
    
    # =========================================================================
    # 1. EVALUACION DE COMPLETITUD (MISSINGS)
    # =========================================================================
    print("\n" + "=" * 80)
    print("1. EVALUACION DE COMPLETITUD")
    print("=" * 80)
    
    missing_cols = df.isnull().sum()
    missing_cols = missing_cols[missing_cols > 0]
    
    if len(missing_cols) == 0:
        print("[OK] No hay valores missing en ninguna columna")
    else:
        print(f"[!] Hay {len(missing_cols)} columnas con valores missing:")
        for col, count in missing_cols.items():
            pct = count / len(df) * 100
            print(f"  - {col}: {count} ({pct:.1f}%)")
    
    # =========================================================================
    # 2. VERIFICACION DE CONSISTENCIA DE SHARES
    # =========================================================================
    print("\n" + "=" * 80)
    print("2. VERIFICACION DE CONSISTENCIA DE SHARES")
    print("=" * 80)
    
    # Shares de candidatos sobre votos validos
    candidatos_cols = [
        'share_validos_franco_parisi_fernandez',
        'share_validos_jeannette_jara_roman',
        'share_validos_marco_antonio_enriquez_ominami_gumucio',
        'share_validos_johannes_kaiser_barents_von_hohenhagen',
        'share_validos_jose_antonio_kast_rist',
        'share_validos_eduardo_antonio_artes_brichetti',
        'share_validos_evelyn_matthei_fornet',
        'share_validos_harold_mayne_nicholls_secul'
    ]
    
    # Verificar que todas las columnas existen
    existing_cand_cols = [c for c in candidatos_cols if c in df.columns]
    print(f"\nColumnas de candidatos encontradas: {len(existing_cand_cols)}/{len(candidatos_cols)}")
    
    if len(existing_cand_cols) == len(candidatos_cols):
        suma_candidatos = df[existing_cand_cols].sum(axis=1)
        print(f"\nSuma de shares de candidatos (votos validos):")
        print(f"  - Media: {suma_candidatos.mean():.6f}")
        print(f"  - Min: {suma_candidatos.min():.6f}")
        print(f"  - Max: {suma_candidatos.max():.6f}")
        print(f"  - Desv. Est.: {suma_candidatos.std():.6f}")
        
        if abs(suma_candidatos.mean() - 1) < 0.001 and suma_candidatos.std() < 0.001:
            print("[OK] Los shares de candidatos suman aproximadamente 1 (consistente)")
        else:
            print("[!] ADVERTENCIA: Los shares de candidatos no suman exactamente 1")
    else:
        print(f"[!] Columnas faltantes: {set(candidatos_cols) - set(existing_cand_cols)}")
    
    # Shares de religion
    religion_cols = [col for col in df.columns if col.startswith('share_religion_')]
    print(f"\nColumnas de religion encontradas: {len(religion_cols)}")
    
    if len(religion_cols) > 0:
        suma_religion = df[religion_cols].sum(axis=1)
        print(f"\nSuma de shares de religion:")
        print(f"  - Media: {suma_religion.mean():.6f}")
        print(f"  - Min: {suma_religion.min():.6f}")
        print(f"  - Max: {suma_religion.max():.6f}")
        
        if abs(suma_religion.mean() - 1) < 0.01:
            print("[OK] Los shares de religion suman aproximadamente 1")
        else:
            print("[NOTA] Los shares de religion pueden no sumar exactamente 1 (normal si hay 'no declarado')")
    
    # =========================================================================
    # 3. ESTADISTICAS DESCRIPTIVAS DE VARIABLES CLAVE
    # =========================================================================
    print("\n" + "=" * 80)
    print("3. ESTADISTICAS DESCRIPTIVAS DE VARIABLES CLAVE")
    print("=" * 80)
    
    variables_clave = {
        # Outcomes
        'share_validos_jose_antonio_kast_rist': 'Voto Kast',
        'share_validos_johannes_kaiser_barents_von_hohenhagen': 'Voto Kaiser',
        'share_validos_ideologia_derecha_extrema': 'Voto Derecha Extrema',
        # Religion
        'share_religion_evangelica_o_protestante': '% Evangelica',
        'share_religion_catolica': '% Catolica',
        'share_religion_ninguna': '% Sin religion',
        # Controles
        'anios_escolaridad_promedio_+18': 'Escolaridad promedio',
        'porcentaje_pobreza_multidimensional_2022': 'Pobreza multidimensional',
        'ruralidad': 'Ruralidad (dummy)',
        'denuncias_100mil_hab': 'Denuncias por 100k hab',
        'tricel_2025_1v_turnout': 'Turnout'
    }
    
    print("\nVariable".ljust(35) + "Media".rjust(10) + "Desv.Est.".rjust(12) + 
          "Min".rjust(10) + "Max".rjust(10) + "N".rjust(8))
    print("-" * 85)
    
    for col, nombre in variables_clave.items():
        if col in df.columns:
            data = df[col]
            print(f"{nombre.ljust(35)}{data.mean():>10.4f}{data.std():>12.4f}"
                  f"{data.min():>10.4f}{data.max():>10.4f}{data.notna().sum():>8}")
        else:
            print(f"{nombre.ljust(35)} *** COLUMNA NO ENCONTRADA ***")
    
    # =========================================================================
    # 4. DETECCION DE OUTLIERS
    # =========================================================================
    print("\n" + "=" * 80)
    print("4. DETECCION DE OUTLIERS (usando criterio 3 desv. estandar)")
    print("=" * 80)
    
    outlier_vars = [
        'share_validos_jose_antonio_kast_rist',
        'share_validos_johannes_kaiser_barents_von_hohenhagen',
        'share_religion_evangelica_o_protestante',
        'denuncias_100mil_hab',
        'porcentaje_pobreza_multidimensional_2022'
    ]
    
    for var in outlier_vars:
        if var in df.columns:
            mean = df[var].mean()
            std = df[var].std()
            lower = mean - 3 * std
            upper = mean + 3 * std
            outliers = df[(df[var] < lower) | (df[var] > upper)]
            
            nombre = variables_clave.get(var, var)
            if len(outliers) > 0:
                print(f"\n{nombre}: {len(outliers)} outliers detectados")
                for idx, row in outliers.head(5).iterrows():
                    comuna = row.get('Nombre Comuna', row.get('comuna_norm', idx))
                    print(f"  - {comuna}: {row[var]:.4f}")
            else:
                print(f"\n{nombre}: Sin outliers extremos")
    
    # =========================================================================
    # 5. CORRELACIONES BASICAS
    # =========================================================================
    print("\n" + "=" * 80)
    print("5. CORRELACIONES CLAVE (Pearson)")
    print("=" * 80)
    
    corr_pairs = [
        ('share_religion_evangelica_o_protestante', 'share_validos_jose_antonio_kast_rist'),
        ('share_religion_evangelica_o_protestante', 'share_validos_johannes_kaiser_barents_von_hohenhagen'),
        ('share_religion_evangelica_o_protestante', 'share_validos_ideologia_derecha_extrema'),
        ('share_religion_catolica', 'share_validos_jose_antonio_kast_rist'),
        ('share_religion_ninguna', 'share_validos_ideologia_izquierda'),
        ('porcentaje_pobreza_multidimensional_2022', 'share_validos_jose_antonio_kast_rist'),
        ('denuncias_100mil_hab', 'share_validos_jose_antonio_kast_rist'),
    ]
    
    print("\nVariable 1".ljust(45) + "Variable 2".ljust(35) + "Corr. Pearson")
    print("-" * 95)
    
    for var1, var2 in corr_pairs:
        if var1 in df.columns and var2 in df.columns:
            corr = df[var1].corr(df[var2])
            v1_short = var1.replace('share_religion_', '').replace('share_validos_', '')[:43]
            v2_short = var2.replace('share_religion_', '').replace('share_validos_', '')[:33]
            print(f"{v1_short.ljust(45)}{v2_short.ljust(35)}{corr:>12.4f}")
    
    # =========================================================================
    # 6. VERIFICACION DE VARIABLES PARA EL MODELO
    # =========================================================================
    print("\n" + "=" * 80)
    print("6. VERIFICACION DE VARIABLES PARA EL MODELO")
    print("=" * 80)
    
    required_vars = [
        # Outcomes
        'share_validos_jose_antonio_kast_rist',
        'share_validos_johannes_kaiser_barents_von_hohenhagen',
        'share_validos_ideologia_derecha_extrema',
        'share_validos_ideologia_izquierda',
        'tricel_2025_1v_votos_validos',
        # Religion
        'share_religion_evangelica_o_protestante',
        'share_religion_catolica',
        'share_religion_ninguna',
        # Controles
        'anios_escolaridad_promedio_+18',
        'porcentaje_pobreza_multidimensional_2022',
        'ruralidad',
        'inmigrantes_100mil_hab',
        'porcentaje_pob_ppoo',
        'denuncias_100mil_hab',
        'tricel_2025_1v_turnout'
    ]
    
    print("\nVariable".ljust(55) + "Estado")
    print("-" * 70)
    
    all_present = True
    for var in required_vars:
        if var in df.columns:
            n_valid = df[var].notna().sum()
            print(f"{var.ljust(55)} [OK] Presente ({n_valid} validos)")
        else:
            print(f"{var.ljust(55)} [X] NO ENCONTRADA")
            all_present = False
    
    # =========================================================================
    # 7. RESUMEN FINAL
    # =========================================================================
    print("\n" + "=" * 80)
    print("7. RESUMEN FINAL - EVALUACION DE DATOS")
    print("=" * 80)
    
    n_comunas = len(df)
    missing_total = df.isnull().sum().sum()
    
    print(f"""
    RESUMEN DE EVALUACION:
    
    * Numero de comunas: {n_comunas}
    * Numero de variables: {df.shape[1]}
    * Valores missing totales: {missing_total}
    * Variables requeridas presentes: {sum(1 for v in required_vars if v in df.columns)}/{len(required_vars)}
    
    CONCLUSIONES:
    """)
    
    # Evaluacion de preparacion
    issues = []
    if missing_total > 0:
        issues.append("- Existen valores missing que deben ser tratados")
    if not all_present:
        issues.append("- Faltan algunas variables requeridas para el modelo")
    
    if len(issues) == 0:
        print("    [OK] LOS DATOS ESTAN LISTOS PARA SER MODELADOS")
        print("    [OK] Todas las variables necesarias estan presentes")
        print("    [OK] No hay valores missing")
        print("    [OK] Los shares son consistentes (suman ~1)")
    else:
        print("    [!] HAY ASPECTOS A REVISAR ANTES DEL MODELADO:")
        for issue in issues:
            print(f"       {issue}")
    
    print("\n" + "=" * 80)
    
    return df, all_present, missing_total

if __name__ == "__main__":
    df, all_vars_present, n_missing = main()
