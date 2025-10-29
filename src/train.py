import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pathlib
import os
from features import feature_engineer

INPUT_FILE = 'data/synthetic_transactions.csv'
MODEL_FILE = 'models/fraud_model.joblib'

def load_data(path):
    """Carga los datos desde el CSV."""
    print(f"Cargando datos desde {path}...")
    return pd.read_csv(path)

def build_pipeline():
    """Construye la pipeline de preprocesamiento y el modelo."""
    
    # Definir las columnas para cada transformación
    
    # Características numéricas que van al StandardScaler
    numeric_features = [
        'Age', 
        'Transaction_Amount', 
        'Account_Balance', 
        'amount_to_balance_ratio' # Nuestra nueva característica
    ]
    
    # Características categóricas que van al OneHotEncoder
    categorical_features = [
        'Gender',
        'Account_Type',
        'Transaction_Type',
        'Merchant_Category',
        'is_home_location',  # Nuestra nueva característica
        'Transaction_Time',  # Hora (tratada como categoría)
        'Transaction_Date',  # Día de la semana (tratada como categoría)
        'Transaction_Device' # Esta podría tener alta cardinalidad
    ]

    # Crear el transformador numérico
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    # Crear el transformador categórico
    # handle_unknown='ignore' es VITAL para la API.
    # Si la API ve un nuevo dispositivo o ciudad, no fallará.
    # build OneHotEncoder with sklearn compatibility
    try:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

    categorical_transformer = Pipeline(steps=[
        ('onehot', ohe)
    ])

    # Combinar transformadores usando ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'  # Ignora todas las columnas no listadas
    )

    # Crear la pipeline final
    # 1. Preprocesa los datos
    # 2. Entrena el clasificador de RandomForest
    # class_weight='balanced' es CLAVE porque tus datos están desbalanceados (5% fraude)
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            random_state=42, 
            n_estimators=100,
            class_weight='balanced',
            n_jobs=-1
        ))
    ])
    
    return pipeline

def main():
    """Función principal para entrenar y guardar el modelo."""
    
    # Cargar y preparar datos
    df = load_data(INPUT_FILE)
    df = feature_engineer(df)

    # Definir X (características) e y (objetivo)
    # El pipeline tomará df y seleccionará las columnas definidas en `build_pipeline`
    X = df
    y = df['Is_Suspicious']
    
    # Dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Construir y entrenar el pipeline
    print("Construyendo y entrenando el pipeline...")
    model_pipeline = build_pipeline()
    model_pipeline.fit(X_train, y_train)
    
    # Evaluar el modelo
    print("\n--- Evaluación del Modelo en Datos de Prueba ---")
    y_pred = model_pipeline.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['Normal (0)', 'Sospechoso (1)']))
    
    # Guardar el pipeline
    # ensure model dir exists
    model_path = pathlib.Path(MODEL_FILE)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Guardando el pipeline en {MODEL_FILE}...")
    joblib.dump(model_pipeline, MODEL_FILE)
    print("¡Modelo guardado exitosamente!")

if __name__ == "__main__":
    main()
