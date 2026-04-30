# src/models.py — Train classification and regression models

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from config import PROCESSED_DIR, MODELS_DIR, TRAIN_CUTOFF, RANDOM_STATE


FEATURE_COLS = [
    'ma_7', 'ma_30', 'volatility_7', 'momentum_14',
    'volume_change', 'price_to_ma7', 'price_to_ma30',
    'sentiment_score', 'sentiment_yesterday', 'sentiment_3day_avg'
]

CLASSIFICATION_TARGET = 'price_direction'
REGRESSION_TARGET     = 'daily_return'


def load_featured() -> pd.DataFrame:
    filepath = os.path.join(PROCESSED_DIR, "featured_df.csv")
    df = pd.read_csv(filepath, parse_dates=['date'])
    print(f"Featured data loaded: {df.shape}")
    return df


def split_data(df: pd.DataFrame, target: str):
    """Chronological train/test split — never shuffle time series."""
    train = df[df['date'] < TRAIN_CUTOFF].copy()
    test  = df[df['date'] >= TRAIN_CUTOFF].copy()

    X_train = train[FEATURE_COLS].fillna(0).replace([np.inf, -np.inf], 0)
    X_test  = test[FEATURE_COLS].fillna(0).replace([np.inf, -np.inf], 0)
    y_train = train[target]
    y_test  = test[target]

    print(f"Train: {len(train)} rows | Test: {len(test)} rows")
    return X_train, X_test, y_train, y_test


def scale(X_train, X_test):
    """StandardScaler — fit on train only, transform both."""
    # Safety: ensure no NaN/±inf reach sklearn scalers
    X_train = np.nan_to_num(np.asarray(X_train, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    X_test  = np.nan_to_num(np.asarray(X_test, dtype=float),  nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    return X_train_sc, X_test_sc, scaler


def train_classification_models(df: pd.DataFrame) -> dict:
    """Train Logistic Regression, Random Forest, XGBoost classifiers."""
    print("\n--- CLASSIFICATION MODELS ---")
    X_train, X_test, y_train, y_test = split_data(df, CLASSIFICATION_TARGET)
    X_train_sc, X_test_sc, scaler = scale(X_train, X_test)

    models = {}

    # Logistic Regression
    print("Training Logistic Regression...")
    lr = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    lr.fit(X_train_sc, y_train)
    models['logistic_regression'] = {
        'model': lr, 'scaler': scaler,
        'X_test': X_test_sc, 'y_test': y_test,
        'X_test_raw': X_test
    }

    # Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    models['random_forest'] = {
        'model': rf, 'scaler': None,
        'X_test': X_test, 'y_test': y_test,
        'X_test_raw': X_test
    }

    # XGBoost
    print("Training XGBoost...")
    xgb = XGBClassifier(n_estimators=100, random_state=RANDOM_STATE,
                         eval_metric='logloss', verbosity=0)
    xgb.fit(X_train, y_train)
    models['xgboost'] = {
        'model': xgb, 'scaler': None,
        'X_test': X_test, 'y_test': y_test,
        'X_test_raw': X_test
    }

    return models


def train_regression_models(df: pd.DataFrame) -> dict:
    """Train Linear Regression and Random Forest Regressor."""
    print("\n--- REGRESSION MODELS ---")
    X_train, X_test, y_train, y_test = split_data(df, REGRESSION_TARGET)
    X_train_sc, X_test_sc, scaler = scale(X_train, X_test)

    models = {}

    print("Training Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    models['linear_regression'] = {
        'model': lr, 'scaler': scaler,
        'X_test': X_test_sc, 'y_test': y_test
    }

    print("Training Random Forest Regressor...")
    rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    models['rf_regressor'] = {
        'model': rf, 'scaler': None,
        'X_test': X_test, 'y_test': y_test
    }

    return models


def save_models(clf_models: dict, reg_models: dict):
    """Save all models and scalers to models/ folder using joblib."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    for name, bundle in clf_models.items():
        joblib.dump(bundle['model'], os.path.join(MODELS_DIR, f"{name}.pkl"))
        if bundle['scaler']:
            joblib.dump(bundle['scaler'], os.path.join(MODELS_DIR, f"{name}_scaler.pkl"))

    for name, bundle in reg_models.items():
        joblib.dump(bundle['model'], os.path.join(MODELS_DIR, f"{name}.pkl"))
        if bundle['scaler']:
            joblib.dump(bundle['scaler'], os.path.join(MODELS_DIR, f"{name}_scaler.pkl"))

    print(f"\nAll models saved to: {MODELS_DIR}")


if __name__ == "__main__":
    df = load_featured()
    clf_models = train_classification_models(df)
    reg_models = train_regression_models(df)
    save_models(clf_models, reg_models)
    print("\nAll models trained and saved successfully!")
    print("Models saved:", os.listdir(MODELS_DIR))