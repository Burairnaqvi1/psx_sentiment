# src/features.py — Feature engineering for ML models

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from config import PROCESSED_DIR


def load_master() -> pd.DataFrame:
    filepath = os.path.join(PROCESSED_DIR, "master_df.csv")
    df = pd.read_csv(filepath, parse_dates=['date'])
    print(f"Master loaded: {df.shape}")
    return df


def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """7-day and 30-day moving averages of close price per company."""
    df['ma_7']  = df.groupby('company')['close'].transform(
        lambda x: x.rolling(7, min_periods=1).mean())
    df['ma_30'] = df.groupby('company')['close'].transform(
        lambda x: x.rolling(30, min_periods=1).mean())
    return df


def add_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """7-day rolling standard deviation of daily returns per company."""
    df['volatility_7'] = df.groupby('company')['daily_return'].transform(
        lambda x: x.rolling(7, min_periods=1).std().fillna(0))
    return df


def add_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """14-day momentum: current close minus close 14 days ago."""
    df['momentum_14'] = df.groupby('company')['close'].transform(
        lambda x: x.diff(14).fillna(0))
    return df


def add_volume_change(df: pd.DataFrame) -> pd.DataFrame:
    """Percentage change in trading volume per company."""
    df['volume_change'] = df.groupby('company')['volume'].transform(
        lambda x: x.pct_change().fillna(0) * 100)
    return df


def add_price_distance(df: pd.DataFrame) -> pd.DataFrame:
    """Distance of current price from 7-day and 30-day MA (as %)."""
    df['price_to_ma7']  = ((df['close'] - df['ma_7'])  / df['ma_7'])  * 100
    df['price_to_ma30'] = ((df['close'] - df['ma_30']) / df['ma_30']) * 100
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run all feature engineering steps."""
    print("Engineering features...")
    df = df.sort_values(['company', 'date']).reset_index(drop=True)
    df = add_moving_averages(df)
    df = add_volatility(df)
    df = add_momentum(df)
    df = add_volume_change(df)
    df = add_price_distance(df)
    print(f"Features added. Final shape: {df.shape}")
    print(f"New columns: ma_7, ma_30, volatility_7, momentum_14, volume_change, price_to_ma7, price_to_ma30")
    return df


def save_features(df: pd.DataFrame, filename: str = "featured_df.csv") -> str:
    filepath = os.path.join(PROCESSED_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Featured DataFrame saved to: {filepath}")
    return filepath


if __name__ == "__main__":
    df = load_master()
    df = build_features(df)
    save_features(df)
    print("\nFeature summary:")
    feature_cols = ['ma_7', 'ma_30', 'volatility_7', 'momentum_14',
                    'volume_change', 'price_to_ma7', 'price_to_ma30']
    print(df[feature_cols].describe().round(3))