"""
01_evaluar_calidad_datos.py
============================
Script de evaluación de la calidad de los datos para el modelo fractional logit.

Este script verifica:
1. Completitud del dataset (missing values)
2. Validez de proporciones (rango [0,1])
3. Consistencia de sumas (shares por candidato suman 1)
4. Varianza suficiente en variables clave
5. Identificación de comunas atípicas

Ejecutar con:
    python 01_evaluar_calidad_datos.py

Salida: Informe en consola y archivo de reporte
"""

import pandas as pd
import numpy as np
from pathlib import Path

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "df_integrado" / "df_integrado_sin_missing_ideologia.csv"
OUTPUT_DIR = BASE_DIR / "Resultados" / "Evaluacion"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# FUNCIONES DE EVALUACIÓN
# =============================================================================

def cargar_datos():
    """Carga el dataset y muestra información básica."""
    print("=" * 80)
    print("EVALUACIÓN DE CALIDAD DE DATOS")
    print("=" * 80)
    
    df = pd.read_csv(DATA_PATH)
    print(f"\n1. INFORMACIÓN BÁSICA DEL DATASET")
    print(f"   - Archivo: {DATA_PATH.name}")
    print(f"   - Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
    print(f"   - Comunas únicas: {df['Nombre Comuna'].nunique() if 'Nombre Comuna' in df.columns else 'N/A'}")
    
    return df


def evaluar_missing_values(df):
    """Evalúa valores faltantes en el dataset."""
    print(f"\n2. VALORES FALTANTES (MISSING VALUES)")
    print("-" * 60)
    
    total_missing = df.isnull().sum().sum()
    pct_missing = (total_missing / (df.shape[0] * df.shape[1])) * 100
    
    if total_missing == 0:
        print("   ✓ EXCELENTE: No hay valores faltantes en el dataset")
        resultado = "LISTO"
    else:
        print(f"   ⚠ ADVERTENCIA: {total_missing} valores faltantes ({pct_missing:.2f}%)")
        cols_with_missing = df.columns[df.isnull().any()].tolist()
        print(f"   Columnas afectadas: {cols_with_missing[:10]}...")
        resultado = "REVISAR"
    
    return {"total_missing": total_missing, "pct_missing": pct_missing, "resultado": resultado}


def evaluar_proporciones(df):
    """Verifica que las proporciones estén en rango [0, 1]."""
    print(f"\n3. VALIDEZ DE PROPORCIONES")
    print("-" * 60)
    
    # Variables de share electoral
    share_cols_electoral = [col for col in df.columns if 'share_validos' in col]
    
    # Variables de share religión
    share_cols_religion = [col for col in df.columns if 'share_religion' in col]
    
    all_share_cols = share_cols_electoral + share_cols_religion
    
    problemas = []
    for col in all_share_cols:
        if col in df.columns:
            min_val = df[col].min()
            max_val = df[col].max()
            if min_val < 0 or max_val > 1:
                problemas.append(f"   ⚠ {col}: min={min_val:.4f}, max={max_val:.4f}")
    
    if not problemas:
        print("   ✓ EXCELENTE: Todas las proporciones están en rango [0, 1]")
        print(f"   Variables verificadas: {len(all_share_cols)} shares electorales y religiosos")
        resultado = "LISTO"
    else:
        print("   ⚠ PROBLEMAS encontrados:")
        for p in problemas:
            print(p)
        resultado = "REVISAR"
    
    return {"n_vars_verificadas": len(all_share_cols), "problemas": len(problemas), "resultado": resultado}


def evaluar_sumas_shares(df):
    """Verifica que los shares por candidato sumen aproximadamente 1."""
    print(f"\n4. CONSISTENCIA DE SUMAS (SHARES POR CANDIDATO)")
    print("-" * 60)
    
    # Columnas de candidatos (sobre votos válidos)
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
    
    # Filtrar solo las que existen
    candidatos_existentes = [col for col in candidatos_cols if col in df.columns]
    
    if len(candidatos_existentes) > 0:
        df['suma_shares_candidatos'] = df[candidatos_existentes].sum(axis=1)
        mean_suma = df['suma_shares_candidatos'].mean()
        std_suma = df['suma_shares_candidatos'].std()
        
        print(f"   Suma promedio de shares: {mean_suma:.6f}")
        print(f"   Desviación estándar: {std_suma:.6f}")
        
        if abs(mean_suma - 1.0) < 0.001:
            print("   ✓ EXCELENTE: Los shares de candidatos suman exactamente 1")
            resultado = "LISTO"
        else:
            print(f"   ⚠ ADVERTENCIA: La suma difiere de 1 por {abs(mean_suma - 1.0):.6f}")
            resultado = "REVISAR"
        
        # Limpiar columna temporal
        df.drop('suma_shares_candidatos', axis=1, inplace=True)
    else:
        print("   ⚠ No se encontraron columnas de shares de candidatos")
        resultado = "REVISAR"
        mean_suma = None
    
    return {"suma_promedio": mean_suma, "resultado": resultado}


def evaluar_variacion(df):
    """Evalúa la variación en variables clave para el modelo."""
    print(f"\n5. VARIACIÓN EN VARIABLES CLAVE")
    print("-" * 60)
    
    vars_clave = {
        'share_validos_jose_antonio_kast_rist': 'Voto Kast',
        'share_validos_johannes_kaiser_barents_von_hohenhagen': 'Voto Kaiser',
        'share_validos_ideologia_derecha_extrema': 'Voto Derecha Extrema',
        'share_religion_evangelica_o_protestante': '% Evangélica',
        'share_religion_catolica': '% Católica',
        'share_religion_ninguna': '% Sin religión'
    }
    
    resultados = []
    for col, nombre in vars_clave.items():
        if col in df.columns:
            mean = df[col].mean()
            std = df[col].std()
            cv = (std / mean) * 100 if mean > 0 else 0  # Coeficiente de variación
            min_val = df[col].min()
            max_val = df[col].max()
            
            print(f"\n   {nombre}:")
            print(f"      Media: {mean:.4f}, SD: {std:.4f}")
            print(f"      Rango: [{min_val:.4f}, {max_val:.4f}]")
            print(f"      CV: {cv:.1f}%")
            
            if cv >= 20:
                print(f"      ✓ Variación suficiente")
            else:
                print(f"      ⚠ Baja variación")
            
            resultados.append({
                'variable': nombre,
                'mean': mean,
                'std': std,
                'cv': cv,
                'variacion_ok': cv >= 20
            })
    
    return resultados


def evaluar_variables_bloques_ideologicos(df):
    """Verifica que existan las variables de bloques ideológicos."""
    print(f"\n6. VARIABLES DE BLOQUES IDEOLÓGICOS")
    print("-" * 60)
    
    bloques_esperados = [
        'share_validos_ideologia_izquierda',
        'share_validos_ideologia_centro',
        'share_validos_ideologia_derecha_tradicional',
        'share_validos_ideologia_derecha_populista',
        'share_validos_ideologia_derecha_extrema',
        'share_validos_ideologia_derecha_total'
    ]
    
    existentes = []
    faltantes = []
    
    for bloque in bloques_esperados:
        if bloque in df.columns:
            existentes.append(bloque)
            mean_val = df[bloque].mean()
            print(f"   ✓ {bloque}: media = {mean_val:.4f}")
        else:
            faltantes.append(bloque)
            print(f"   ✗ {bloque}: NO ENCONTRADA")
    
    if len(faltantes) == 0:
        print(f"\n   ✓ EXCELENTE: Todas las variables de bloques están presentes")
        resultado = "LISTO"
    else:
        print(f"\n   ⚠ FALTAN {len(faltantes)} variables de bloques")
        resultado = "CREAR"
    
    return {"existentes": existentes, "faltantes": faltantes, "resultado": resultado}


def evaluar_comunas_atipicas(df):
    """Identifica comunas con valores extremos que podrían afectar el modelo."""
    print(f"\n7. COMUNAS ATÍPICAS")
    print("-" * 60)
    
    # Comunas con pocos votos
    if 'tricel_2025_1v_votos_validos' in df.columns:
        comunas_pequenas = df[df['tricel_2025_1v_votos_validos'] < 1000]
        print(f"   Comunas con < 1,000 votos válidos: {len(comunas_pequenas)}")
        if len(comunas_pequenas) > 0:
            nombres = comunas_pequenas['Nombre Comuna'].head(5).tolist()
            print(f"   Ejemplos: {nombres}")
    
    # Comunas con % evangélica muy alto
    if 'share_religion_evangelica_o_protestante' in df.columns:
        q99 = df['share_religion_evangelica_o_protestante'].quantile(0.99)
        comunas_alta_evan = df[df['share_religion_evangelica_o_protestante'] > q99]
        print(f"   Comunas con % evangélica > P99: {len(comunas_alta_evan)}")
        if len(comunas_alta_evan) > 0:
            nombres = comunas_alta_evan['Nombre Comuna'].tolist()
            print(f"   {nombres}")
    
    return {"comunas_pequenas": len(comunas_pequenas) if 'tricel_2025_1v_votos_validos' in df.columns else 0}


def generar_resumen_final(resultados):
    """Genera un resumen final de la evaluación."""
    print(f"\n" + "=" * 80)
    print("RESUMEN DE EVALUACIÓN")
    print("=" * 80)
    
    listo_para_modelar = True
    
    for nombre, resultado in resultados.items():
        if isinstance(resultado, dict) and 'resultado' in resultado:
            estado = resultado['resultado']
            if estado != "LISTO":
                listo_para_modelar = False
            print(f"   {nombre}: {estado}")
    
    print(f"\n" + "-" * 40)
    if listo_para_modelar:
        print("   ✓✓✓ DATOS LISTOS PARA MODELAR ✓✓✓")
    else:
        print("   ⚠ HAY ASPECTOS QUE REVISAR ANTES DE MODELAR")
    print("-" * 40)
    
    return listo_para_modelar


# =============================================================================
# EJECUCIÓN PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    # Cargar datos
    df = cargar_datos()
    
    # Realizar evaluaciones
    resultados = {}
    resultados['missing_values'] = evaluar_missing_values(df)
    resultados['proporciones'] = evaluar_proporciones(df)
    resultados['sumas_shares'] = evaluar_sumas_shares(df)
    resultados['bloques_ideologicos'] = evaluar_variables_bloques_ideologicos(df)
    
    # Evaluaciones informativas (no afectan el "listo para modelar")
    evaluar_variacion(df)
    evaluar_comunas_atipicas(df)
    
    # Resumen final
    listo = generar_resumen_final(resultados)
    
    print(f"\n[FIN DE EVALUACIÓN]")
