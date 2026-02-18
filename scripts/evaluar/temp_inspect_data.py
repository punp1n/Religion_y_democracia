
import pandas as pd
import numpy as np

file_path = r"C:\Users\Asvaldebenitom\OneDrive - Instituto Nacional de Estadisticas\Artículos\Religión_y_democracia\data\df_integrado\df_integrado_sin_missing_ideologia.csv"

try:
    df = pd.read_csv(file_path)
    print("Dataset Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nMissing Values:\n", df.isnull().sum()[df.isnull().sum() > 0])
    
    print("\nData Types:\n", df.dtypes)
    
    # Check for potential proportion columns (should be between 0 and 1)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print("\nDescriptive Stats for Numeric Cols:\n", df[numeric_cols].describe().transpose()[['min', 'max', 'mean', 'count']])
    
    # Check specifically for the mentioned dependent and independent variables
    expected_vars = [
        'share_validos_jose_antonio_kast_rist',
        'share_validos_johannes_kaiser_barents_von_hohenhagen',
        'share_religion_evangelica_o_protestante',
        'share_religion_catolica',
        'share_religion_ninguna'
    ]
    
    print("\nChecking expected variables:")
    for var in expected_vars:
        if var in df.columns:
            print(f"- {var}: Found. Range [{df[var].min():.4f}, {df[var].max():.4f}]")
        else:
            print(f"- {var}: NOT FOUND")
            
except Exception as e:
    print(f"Error reading file: {e}")
