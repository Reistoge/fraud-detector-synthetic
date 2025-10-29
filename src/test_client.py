import requests
import json

# URL de tu API local
BASE_URL = "http://localhost:4040"

# --- 1. Datos de Prueba para una sola transacción (basado en tu ejemplo) ---
# He modificado algunos campos para simular una transacción NORMAL
normal_transaction = {
    "Customer_ID": "a2ed0609-70eb-4a64-a4c6-4c8325e63b9e",
    "Customer_Name": "Mr. Tyler Sosa",
    "Gender": "Male",
    "Age": 28,
    "State": "New York",  # Hogar
    "City": "New York City", # Hogar
    "Bank_Branch": "Wall Street Branch",
    "Account_Type": "Savings",
    "Transaction_ID": "fc4d0537-0391-46da-a2cf-0f36d415af95",
    "Transaction_Date": "2025-04-02", # Día de semana
    "Transaction_Time": "16:18:46", # Horario normal
    "Transaction_Amount": 231.05,  # Monto bajo
    "Merchant_ID": "f3184bdb-99ae-46df-988a-3ff23b2abf44",
    "Transaction_Type": "Payment",
    "Merchant_Category": "Groceries",
    "Account_Balance": 27543.69,
    "Transaction_Location": "New York City/New York", # Ubicación del hogar
    "Transaction_Currency": "USD",
    "Customer_Contact": "320-719-2813",
    "Transaction_Description": "Money side be wonder could.",
    "Customer_Email": "jay18@example.net",
    "Transaction_Device": "Safari on iPhone 14", # Dispositivo normal
    "IP_Address": "173.174.98.211"
}

# --- 2. Datos de Prueba para una transacción FRAUDULENTA ---
# Patrones: Fuera de estado, hora anómala, dispositivo sospechoso, drenaje de cuenta
fraudulent_transaction = {
    "Customer_ID": "a2ed0609-70eb-4a64-a4c6-4c8325e63b9e",
    "Customer_Name": "Mr. Tyler Sosa",
    "Gender": "Male",
    "Age": 28,
    "State": "New York",      # Hogar
    "City": "New York City",  # Hogar
    "Bank_Branch": "Wall Street Branch",
    "Account_Type": "Savings",
    "Transaction_ID": "aa112233-0391-46da-a2cf-0f36d415af95",
    "Transaction_Date": "2025-04-03",
    "Transaction_Time": "03:15:00",  # Hora anómala
    "Transaction_Amount": 23137.05, # Monto alto (drenaje de cuenta)
    "Merchant_ID": "f3184bdb-99ae-46df-988a-3ff23b2abf44",
    "Transaction_Type": "Payment",
    "Merchant_Category": "Travel",
    "Account_Balance": 27543.69, # El monto es ~85% del saldo
    "Transaction_Location": "Miami/Florida", # Ubicación anómala
    "Transaction_Currency": "USD",
    "Customer_Contact": "320-719-2813",
    "Transaction_Description": "Money side be wonder could.",
    "Customer_Email": "jay18@example.net",
    "Transaction_Device": "Tor Browser", # Dispositivo sospechoso
    "IP_Address": "10.0.0.1"
}

def test_single_prediction():
    """Prueba el endpoint /predict."""
    print("--- Probando /predict (Transacción Fraudulenta) ---")
    try:
        response = requests.post(f"{BASE_URL}/predict", json=fraudulent_transaction)
        response.raise_for_status()  # Lanza error si la API devuelve 4xx o 5xx
        print("Respuesta de la API:")
        print(json.dumps(response.json(), indent=2))
    except requests.exceptions.RequestException as e:
        print(f"Error al contactar la API: {e}")

def test_batch_prediction():
    """Prueba el endpoint /predict-batch."""
    print("\n--- Probando /predict-batch (Normal + Fraudulenta) ---")
    
    batch_payload = {
        "transactions": [normal_transaction, fraudulent_transaction]
    }
    
    try:
        response = requests.post(f"{BASE_URL}/predict-batch", json=batch_payload)
        response.raise_for_status()
        print("Respuesta de la API:")
        print(json.dumps(response.json(), indent=2))
    except requests.exceptions.RequestException as e:
        print(f"Error al contactar la API: {e}")

if __name__ == "__main__":
    # Primero, verifica si la API está en línea
    try:
        requests.get(BASE_URL)
        print("API detectada en línea. Iniciando pruebas...")
        test_single_prediction()
        test_batch_prediction()
    except requests.exceptions.ConnectionError:
        print(f"Error: No se pudo conectar a {BASE_URL}.")
        print("Por favor, asegúrate de que la API (api.py) se esté ejecutando.")
