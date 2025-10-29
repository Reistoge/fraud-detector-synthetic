import pandas as pd
import numpy as np

def feature_engineer(df):
    """
    Shared feature engineering used by both training and the API.
    Keep this logic in one place to avoid drift.
    """
    # 1. Transaction_Time -> hour (robust parsing)
    try:
        df['Transaction_Time'] = pd.to_datetime(df['Transaction_Time'], format='%H:%M:%S', errors='coerce').dt.hour
        if df['Transaction_Time'].isna().all():
            df['Transaction_Time'] = pd.to_datetime(df['Transaction_Time'], errors='coerce').dt.hour
        df['Transaction_Time'] = pd.to_numeric(df['Transaction_Time']).fillna(0).astype(int)
    except Exception:
        df['Transaction_Time'] = pd.to_numeric(df['Transaction_Time'], errors='coerce').fillna(0).astype(int)

    # 2. is_home_location
    def is_home_location(row):
        try:
            tx_city, tx_state = row['Transaction_Location'].split('/')
            return 1 if (tx_city.strip() == row['City'] and tx_state.strip() == row['State']) else 0
        except:
            return 0

    df['is_home_location'] = df.apply(is_home_location, axis=1)

    # 3. amount_to_balance_ratio
    df['amount_to_balance_ratio'] = df['Transaction_Amount'] / (df['Account_Balance'] + 1e-6)
    df['amount_to_balance_ratio'].replace([np.inf, -np.inf], 0, inplace=True)

    # 4. Transaction_Date -> weekday
    try:
        df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date']).dt.dayofweek
    except Exception:
        df['Transaction_Date'] = pd.to_numeric(df['Transaction_Date'], errors='coerce').fillna(0).astype(int)

    return df