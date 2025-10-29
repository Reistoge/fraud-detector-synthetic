import pandas as pd
import joblib
import uvicorn
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from contextlib import asynccontextmanager

# --- Configuración de la App ---

# Diccionario para mantener nuestro modelo cargado
model_cache = {}
MODEL_FILE = 'models/fraud_model.joblib'

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Función de 'lifespan' para cargar el modelo al iniciar
    y liberarlo al apagar.
    """
    print(f"Cargando modelo desde {MODEL_FILE}...")
    try:
        model_cache['model'] = joblib.load(MODEL_FILE)
        print("¡Modelo cargado exitosamente!")
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo del modelo en {MODEL_FILE}")
        model_cache['model'] = None
    
    yield  # La aplicación se ejecuta aquí
    
    # Código de limpieza al apagar
    print("Limpiando y apagando...")
    model_cache.clear()

# Inicializar la app de FastAPI con el lifespan
app = FastAPI(
    title="API de Detección de Fraude",
    description="Una API para predecir transacciones fraudulentas usando un modelo de ML.",
    version="1.0.0",
    lifespan=lifespan
)

# --- Modelos Pydantic (Esquemas de Datos) ---

class TransactionInput(BaseModel):
    """
    Define la estructura de una sola transacción de entrada.
    Debe contener TODAS las columnas que 'feature_engineer' necesita.
    """
    Customer_ID: str
    Customer_Name: str
    Gender: str
    Age: int
    State: str
    City: str
    Bank_Branch: str
    Account_Type: str
    Transaction_ID: str
    Transaction_Date: str  # Ej: "2025-04-02"
    Transaction_Time: str  # Ej: "16:18:46"
    Transaction_Amount: float
    Merchant_ID: str
    Transaction_Type: str
    Merchant_Category: str
    Account_Balance: float
    Transaction_Location: str  # Ej: "New York City/New York"
    Transaction_Currency: str
    Customer_Contact: str
    Transaction_Description: str
    Customer_Email: str
    Transaction_Device: str
    IP_Address: str

class BatchTransactionInput(BaseModel):
    """Define la estructura para predicciones en lote."""
    transactions: List[TransactionInput]

class PredictionOutput(BaseModel):
    """Define la estructura de la respuesta de predicción."""
    prediction: int  # 0 para Normal, 1 para Sospechoso
    probability_suspicious: float
    transaction_id: str

# --- Función de Preprocesamiento de la API ---

def feature_engineer(df):
    """
    Crea características clave para detectar los patrones de fraude.
    ¡¡¡IMPORTANTE!!! Esta función DEBE ser idéntica en model_training.py.
    """
    # 1. Característica de Hora
    try:
        # Intenta analizar el formato HH:MM:SS
        df['Transaction_Time'] = pd.to_datetime(df['Transaction_Time'], format='%H:%M:%S').dt.hour
    except ValueError:
        # Si ya es un entero (p.ej., de una segunda llamada), simplemente úsalo
        df['Transaction_Time'] = pd.to_numeric(df['Transaction_Time'])

    # 2. Característica de Ubicación
    def is_home_location(row):
        try:
            tx_city, tx_state = row['Transaction_Location'].split('/')
            return 1 if (tx_city.strip() == row['City'] and tx_state.strip() == row['State']) else 0
        except:
            return 0
            
    df['is_home_location'] = df.apply(is_home_location, axis=1)

    # 3. Característica de Saldo
    df['amount_to_balance_ratio'] = df['Transaction_Amount'] / (df['Account_Balance'] + 1e-6)
    df['amount_to_balance_ratio'].replace([np.inf, -np.inf], 0, inplace=True)
    
    # 4. Característica de Fecha
    try:
        # Intenta analizar el formato de fecha
        df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date']).dt.dayofweek
    except ValueError:
        # Si ya es un entero (p.ej., de una segunda llamada), simplemente úsalo
        df['Transaction_Date'] = pd.to_numeric(df['Transaction_Date'])

    return df

def get_model():
    """Obtiene el modelo desde el caché, o lanza un error si no está cargado."""
    model = model_cache.get('model')
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="El modelo no está cargado. Por favor, revisa los logs del servidor."
        )
    return model

# --- Endpoints de la API ---

@app.get("/", tags=["General"])
def read_root():
    """Endpoint raíz para verificar que la API está funcionando."""
    return {"status": "API de Detección de Fraude está en línea."}

@app.post("/predict", response_model=PredictionOutput, tags=["Predicciones"])
async def predict(transaction: TransactionInput):
    """Predice si una sola transacción es fraudulenta."""
    model = get_model()
    
    # 1. Convertir entrada Pydantic a DataFrame de Pandas
    input_df = pd.DataFrame([transaction.dict()])
    
    # 2. Aplicar la misma ingeniería de características
    try:
        features_df = feature_engineer(input_df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en preprocesamiento: {str(e)}")
    
    # 3. Realizar predicción
    # El pipeline se encarga de seleccionar columnas, escalar y codificar
    try:
        prediction = model.predict(features_df)[0]
        probability = model.predict_proba(features_df)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error durante la predicción: {str(e)}")

    # 4. Devolver la respuesta
    return PredictionOutput(
        prediction=int(prediction),
        probability_suspicious=float(probability[1]), # Probabilidad de la clase "1" (fraude)
        transaction_id=transaction.Transaction_ID
    )

@app.post("/predict-batch", response_model=List[PredictionOutput], tags=["Predicciones"])
async def predict_batch(batch: BatchTransactionInput):
    """Predice un lote de transacciones."""
    model = get_model()
    
    # 1. Convertir lista de transacciones Pydantic a DataFrame
    transactions_list = [t.dict() for t in batch.transactions]
    if not transactions_list:
        return []
        
    input_df = pd.DataFrame(transactions_list)
    
    # 2. Aplicar ingeniería de características
    try:
        features_df = feature_engineer(input_df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en preprocesamiento: {str(e)}")
    
    # 3. Realizar predicciones
    try:
        predictions = model.predict(features_df)
        probabilities = model.predict_proba(features_df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error durante la predicción en lote: {str(e)}")

    # 4. Formatear y devolver la respuesta
    results = []
    for i, tx_id in enumerate(input_df['Transaction_ID']):
        results.append(PredictionOutput(
            prediction=int(predictions[i]),
            probability_suspicious=float(probabilities[i][1]),
            transaction_id=tx_id
        ))
        
    return results

# --- Ejecutar la API ---

if __name__ == "__main__":
    """
    Ejecuta la API usando Uvicorn.
    El puerto 4040 es el que solicitaste.
 
    """
    uvicorn.run(app, port=4040)
