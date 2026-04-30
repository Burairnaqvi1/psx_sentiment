# src/evaluator.py — Model evaluation, metrics, and SHAP analysis

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix, mean_squared_error,
                             mean_absolute_error)
from config import PROCESSED_DIR, MODELS_DIR, TRAIN_CUTOFF, RANDOM_STATE
from src.models import FEATURE_COLS, CLASSIFICATION_TARGET, REGRESSION_TARGET


def load_data():
    filepath = os.path.join(PROCESSED_DIR, "featured_df.csv")
    df = pd.read_csv(filepath, parse_dates=['date'])
    test = df[df['date'] >= TRAIN_CUTOFF].copy()
    X_test = test[FEATURE_COLS].fillna(0).replace([np.inf, -np.inf], 0)
    return test, X_test


def load_model(name: str):
    return joblib.load(os.path.join(MODELS_DIR, f"{name}.pkl"))


def load_scaler(name: str):
    path = os.path.join(MODELS_DIR, f"{name}_scaler.pkl")
    return joblib.load(path) if os.path.exists(path) else None


def evaluate_classifiers(test_df, X_test) -> pd.DataFrame:
    """Evaluate all 3 classifiers and return comparison table."""
    print("\n--- CLASSIFICATION EVALUATION ---")
    y_test = test_df[CLASSIFICATION_TARGET]

    results = []
    clf_names = ['logistic_regression', 'random_forest', 'xgboost']

    for name in clf_names:
        model  = load_model(name)
        scaler = load_scaler(name)
        X      = scaler.transform(X_test) if scaler else X_test

        y_pred = model.predict(X)

        results.append({
            'Model':     name.replace('_', ' ').title(),
            'Accuracy':  round(accuracy_score(y_test, y_pred), 4),
            'F1 Score':  round(f1_score(y_test, y_pred), 4),
            'Precision': round(precision_score(y_test, y_pred), 4),
            'Recall':    round(recall_score(y_test, y_pred), 4)
        })

        print(f"\n{name}:")
        print(f"  Accuracy:  {results[-1]['Accuracy']}")
        print(f"  F1 Score:  {results[-1]['F1 Score']}")
        print(f"  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(PROCESSED_DIR, "classification_results.csv"), index=False)
    print("\nClassification results saved.")
    return results_df


def evaluate_regressors(test_df, X_test) -> pd.DataFrame:
    """Evaluate regression models and return comparison table."""
    print("\n--- REGRESSION EVALUATION ---")
    y_test = test_df[REGRESSION_TARGET]

    results = []
    reg_names = ['linear_regression', 'rf_regressor']

    for name in reg_names:
        model  = load_model(name)
        scaler = load_scaler(name)
        X      = scaler.transform(X_test) if scaler else X_test

        y_pred = model.predict(X)
        rmse   = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)
        mae    = round(mean_absolute_error(y_test, y_pred), 4)

        results.append({
            'Model': name.replace('_', ' ').title(),
            'RMSE':  rmse,
            'MAE':   mae
        })

        print(f"\n{name}: RMSE={rmse}, MAE={mae}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(PROCESSED_DIR, "regression_results.csv"), index=False)
    print("Regression results saved.")
    return results_df


def run_shap(X_test):
    """Run SHAP analysis on Random Forest classifier."""
    print("\n--- SHAP ANALYSIS ---")
    model = load_model('random_forest')

    X_sample = X_test.sample(200, random_state=RANDOM_STATE).reset_index(drop=True)
    explainer  = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classification shap_values is a list — take class 1
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    shap_df = pd.DataFrame({
        'feature':    FEATURE_COLS,
        'importance': np.abs(sv).mean(axis=0)
    }).sort_values('importance', ascending=False)

    print("\nFeature importance (SHAP):")
    print(shap_df.to_string(index=False))

    shap_df.to_csv(os.path.join(PROCESSED_DIR, "shap_importance.csv"), index=False)
    print("SHAP results saved.")
    return shap_df


if __name__ == "__main__":
    test_df, X_test = load_data()

    clf_results = evaluate_classifiers(test_df, X_test)
    reg_results = evaluate_regressors(test_df, X_test)
    shap_results = run_shap(X_test)

    print("\n========== FINAL SUMMARY ==========")
    print("\nClassification:")
    print(clf_results.to_string(index=False))
    print("\nRegression:")
    print(reg_results.to_string(index=False))
    print("\nTop 3 Most Important Features (SHAP):")
    print(shap_results.head(3).to_string(index=False))