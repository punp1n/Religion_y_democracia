import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Define path
file_path = r"C:\Users\Asvaldebenitom\OneDrive - Instituto Nacional de Estadisticas\Artículos\Religión_y_democracia\data\df_integrado\df_integrado_sin_missing_ideologia.csv"

def check_methodology():
    print("--- INICIO EVALUACIÓN METODOLÓGICA (Gemini) ---")
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"ERROR: No se pudo leer el CSV. Detalles: {e}")
        return

    # Prepare data
    # Ensure shares are strictly within (0, 1) if using Logit transform manually, 
    # but GLM Binomial handles [0, 1].
    # However, fractional logit (Quasi-Binomial) works on [0, 1].
    
    # Define variables
    y_cols = ['share_validos_jose_antonio_kast_rist', 'share_validos_johannes_kaiser_barents_von_hohenhagen']
    
    # Rename problematic column with '+'
    if 'anios_escolaridad_promedio_+18' in df.columns:
        df = df.rename(columns={'anios_escolaridad_promedio_+18': 'anios_escolaridad'})
    
    # Controls as defined in plan
    # Adding a constant is handled by statsmodels formula or add_constant
    controls = [
        'share_religion_evangelica_o_protestante', # Main predictor
        'anios_escolaridad', 
        'porcentaje_pobreza_multidimensional_2022', 
        'ruralidad', 
        'inmigrantes_100mil_hab', 
        'porcentaje_pob_ppoo', 
        'denuncias_100mil_hab', 
        'tricel_2025_1v_turnout'
    ]
    
    # Check if variables exist
    # Note: df is already renamed, so we check for new names
    missing = [c for c in controls + y_cols if c not in df.columns]
    if missing:
        print(f"CRÍTICO: Faltan variables: {missing}")
        return

    # Clean data for modeling (drop NA if any were missed)
    df_mod = df[y_cols + controls].dropna()
    print(f"N para modelar: {len(df_mod)}")
    
    # Check for multicollinearity (VIF)
    print("\n--- Análisis de Multicolinealidad (VIF) ---")
    X = df_mod[controls]
    X_const = sm.add_constant(X)
    vif_data = pd.DataFrame()
    vif_data["Variable"] = X_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])]
    print(vif_data)
    
    # Run GLM Fractional Logit for each outcome
    for y_col in y_cols:
        print(f"\n--- Modelo Fractional Logit: Outcome = {y_col} ---")
        
        # Check bounds
        ymin, ymax = df_mod[y_col].min(), df_mod[y_col].max()
        if ymin < 0 or ymax > 1:
            print(f"ADVERTENCIA: La variable dependiente {y_col} está fuera de rango [0,1] ({ymin}, {ymax}).")
        
        # Formula
        formula = f"{y_col} ~ {' + '.join(controls)}"
        
        try:
            # GLM with Binomial family and Logit link
            # We use QMLE robust standard errors (cov_type='HC1' or 'HC3')
            model = smf.glm(formula=formula, data=df_mod, family=sm.families.Binomial(link=sm.families.links.Logit()))
            results = model.fit(cov_type='HC1') # Robust SEs
            
            print(results.summary())
            
            # Brief check of residual autocorrelation (simple)
            # Durbin-Watson is for OLS, but we can look at raw residuals
            # Spatial autocorrelation is better checked with Moran's I (requires geopandas/pysal)
            # Here we just check if it runs and gives sensible coefficients.
            
        except Exception as e:
            print(f"FALLO al ajustar modelo: {e}")

    print("\n--- FIN EVALUACIÓN METODOLÓGICA ---")

if __name__ == "__main__":
    check_methodology()