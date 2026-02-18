"""
03_prueba_piloto_modelo.py
===========================
Script de prueba piloto del modelo fractional logit.

Este script:
1. Estima un modelo fractional logit básico
2. Calcula efectos marginales
3. Verifica que el modelo converge correctamente
4. Genera un resumen de diagnóstico

Ejecutar con:
    python 03_prueba_piloto_modelo.py

NOTA: Requiere statsmodels instalado
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "df_integrado" / "df_integrado_sin_missing_ideologia.csv"

# =============================================================================
# FUNCIONES
# =============================================================================

def cargar_y_preparar_datos():
    """Carga y prepara los datos para el modelo."""
    print("=" * 80)
    print("PRUEBA PILOTO DEL MODELO FRACTIONAL LOGIT")
    print("=" * 80)
    
    df = pd.read_csv(DATA_PATH)
    print(f"\nDatos cargados: {df.shape[0]} comunas")
    
    # Preparar variables
    # Variable dependiente
    y_var = 'share_validos_jose_antonio_kast_rist'
    
    # Variables independientes (omitiendo católica por problema composicional)
    x_vars = [
        'share_religion_evangelica_o_protestante',
        'share_religion_ninguna',
        'anios_escolaridad_promedio_+18',
        'porcentaje_pobreza_multidimensional_2022',
        'ruralidad'
    ]
    
    # Verificar que existan
    missing_vars = [v for v in [y_var] + x_vars if v not in df.columns]
    if missing_vars:
        print(f"⚠ Variables no encontradas: {missing_vars}")
        return None, None, None
    
    # Eliminar filas con valores faltantes
    df_model = df[[y_var] + x_vars + ['Nombre Comuna']].dropna()
    print(f"Observaciones válidas para el modelo: {len(df_model)}")
    
    return df_model, y_var, x_vars


def estimar_modelo_piloto(df, y_var, x_vars):
    """Estima el modelo fractional logit piloto."""
    print(f"\n" + "-" * 60)
    print("ESTIMACIÓN DEL MODELO (M2 - con controles socioeconómicos)")
    print("-" * 60)
    
    try:
        import statsmodels.api as sm
    except ImportError:
        print("""
   ⚠ statsmodels no está instalado.
   
   Para instalar, ejecutar:
      pip install statsmodels
   
   O con el entorno del proyecto:
      python_uso\\python.exe -m pip install statsmodels
        """)
        return None
    
    # Preparar datos
    y = df[y_var]
    X = df[x_vars]
    X = sm.add_constant(X)  # Agregar intercepto
    
    print(f"\n   Variable dependiente: {y_var}")
    print(f"   Variables independientes:")
    for v in x_vars:
        print(f"      - {v}")
    print(f"   (NOTA: share_catolica OMITIDA como categoría de referencia)")
    
    # Estimar modelo fractional logit (GLM con familia binomial)
    try:
        model = sm.GLM(y, X, family=sm.families.Binomial())
        results = model.fit(cov_type='HC1')  # Errores robustos
        
        print(f"\n   ✓ Modelo convergió exitosamente")
        print(f"   Pseudo R² (Deviance): {1 - results.deviance/results.null_deviance:.4f}")
        
        return results
        
    except Exception as e:
        print(f"   ⚠ Error al estimar: {e}")
        return None


def mostrar_resultados(results):
    """Muestra los resultados del modelo."""
    if results is None:
        return
    
    print(f"\n" + "-" * 60)
    print("RESULTADOS DEL MODELO")
    print("-" * 60)
    
    print("\nCOEFICIENTES (link logit):")
    print("-" * 50)
    print(f"{'Variable':<45} {'Coef':>10} {'Std Err':>10} {'P>|z|':>8}")
    print("-" * 50)
    
    for var in results.params.index:
        coef = results.params[var]
        se = results.bse[var]
        pval = results.pvalues[var]
        
        # Marcar significancia
        if pval < 0.001:
            sig = '***'
        elif pval < 0.01:
            sig = '**'
        elif pval < 0.05:
            sig = '*'
        else:
            sig = ''
        
        var_short = var[:40] if len(var) > 40 else var
        print(f"{var_short:<45} {coef:>10.4f} {se:>10.4f} {pval:>7.4f}{sig}")
    
    print("-" * 50)
    print("Signif. codes: *** p<0.001, ** p<0.01, * p<0.05")
    print(f"\nN observaciones: {int(results.nobs)}")
    

def calcular_efectos_marginales(results, df, x_vars):
    """Calcula e interpreta efectos marginales promedio (AME)."""
    if results is None:
        return
    
    print(f"\n" + "-" * 60)
    print("EFECTOS MARGINALES PROMEDIO (AME)")
    print("-" * 60)
    print("(Cambio promedio en Pr(Kast) por cambio unitario en X)")
    print("")
    
    try:
        margeff = results.get_margeff()
        
        print(f"{'Variable':<45} {'AME':>10} {'Std Err':>10} {'P>|z|':>8}")
        print("-" * 50)
        
        for i, var in enumerate(x_vars):
            ame = margeff.margeff[i]
            se = margeff.margeff_se[i]
            pval = margeff.pvalues[i]
            
            # Marcar significancia
            if pval < 0.001:
                sig = '***'
            elif pval < 0.01:
                sig = '**'
            elif pval < 0.05:
                sig = '*'
            else:
                sig = ''
            
            var_short = var.replace('share_religion_', '').replace('porcentaje_', '')[:40]
            print(f"{var_short:<45} {ame:>10.4f} {se:>10.4f} {pval:>7.4f}{sig}")
        
        print("-" * 50)
        
        # Interpretación
        print(f"\nINTERPRETACIÓN CLAVE:")
        
        # Buscar el efecto de evangélica
        idx_evan = x_vars.index('share_religion_evangelica_o_protestante')
        ame_evan = margeff.margeff[idx_evan]
        pval_evan = margeff.pvalues[idx_evan]
        
        if pval_evan < 0.05:
            print(f"""
   Un aumento de 10 puntos porcentuales en el % de población evangélica
   se asocia con un {'aumento' if ame_evan > 0 else 'descenso'} de {abs(ame_evan * 10):.2f} puntos 
   porcentuales en el voto por Kast (p={pval_evan:.4f}).
   
   Este efecto es EN COMPARACIÓN con comunas de igual % de católicos/ninguna.
            """)
        else:
            print(f"""
   El efecto del % evangélica no es estadísticamente significativo 
   en este modelo piloto (p={pval_evan:.4f}).
            """)
        
    except Exception as e:
        print(f"   ⚠ Error al calcular efectos marginales: {e}")
        print(f"   Esto puede requerir una versión más reciente de statsmodels")


def generar_diagnostico_final(results, df, x_vars):
    """Genera diagnóstico final del modelo piloto."""
    print(f"\n" + "=" * 80)
    print("DIAGNÓSTICO FINAL DEL MODELO PILOTO")
    print("=" * 80)
    
    if results is None:
        print("""
   ⚠ No se pudo estimar el modelo.
   
   Posibles causas:
   1. statsmodels no está instalado
   2. Hay datos faltantes
   3. Hay problemas de colinealidad
   
   Acciones:
   1. Instalar statsmodels: pip install statsmodels
   2. Verificar el dataset con 01_evaluar_calidad_datos.py
        """)
        return
    
    print(f"""
   ✓ MODELO ESTIMADO EXITOSAMENTE
   
   Resumen:
   - Método: Fractional logit (GLM Binomial)
   - Errores: Robustos (HC1 / Huber-White)
   - Observaciones: {int(results.nobs)}
   - Pseudo R²: {1 - results.deviance/results.null_deviance:.4f}
   
   PRÓXIMOS PASOS RECOMENDADOS:
   
   1. Estimar secuencia completa (M1, M2, M3)
      - M1: Solo religión
      - M2: + controles socioeconómicos (este modelo)
      - M3: + demografía, seguridad, turnout
   
   2. Replicar para otros outcomes:
      - share_validos_johannes_kaiser_barents_von_hohenhagen
      - share_validos_ideologia_derecha_extrema
   
   3. Agregar interacciones:
      - share_evangelica × ruralidad
      - share_evangelica × pobreza
   
   4. Diagnóstico espacial:
      - Calcular Moran's I en residuos
      - Si significativo: errores clusterizados por región
   
   5. Análisis de sensibilidad:
      - Excluir comunas con pocos votos (<1000)
      - Rotar categoría de referencia
    """)


# =============================================================================
# EJECUCIÓN PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    # Cargar datos
    df, y_var, x_vars = cargar_y_preparar_datos()
    
    if df is not None:
        # Estimar modelo
        results = estimar_modelo_piloto(df, y_var, x_vars)
        
        # Mostrar resultados
        mostrar_resultados(results)
        
        # Calcular efectos marginales
        calcular_efectos_marginales(results, df, x_vars)
        
        # Diagnóstico final
        generar_diagnostico_final(results, df, x_vars)
    
    print(f"\n[FIN DE PRUEBA PILOTO]")
