# src/preprocessor.py — Merges stock data with sentiment, creates master DataFrame

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from config import RAW_DIR, PROCESSED_DIR


def load_stock_data() -> pd.DataFrame:
    """Load raw stock price data."""
    filepath = os.path.join(RAW_DIR, "raw_stock_data.csv")
    df = pd.read_csv(filepath, parse_dates=['date'])
    print(f"Stock data loaded: {df.shape}")
    return df


def load_sentiment_data() -> pd.DataFrame:
    """Load daily aggregated sentiment data."""
    filepath = os.path.join(PROCESSED_DIR, "daily_sentiment.csv")
    df = pd.read_csv(filepath, parse_dates=['date'])
    print(f"Sentiment data loaded: {df.shape}")
    return df


def merge_stock_sentiment(stock_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge stock prices with sentiment on date + company.
    Stock data is the base — sentiment fills in where available.
    """
    print("Merging stock and sentiment data...")

    stock_df['date'] = pd.to_datetime(stock_df['date']).dt.normalize()
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.normalize()

    merged = pd.merge(stock_df, sentiment_df, on=['date', 'company'], how='left')

    # Fill missing sentiment with 0 (neutral) — no news = neutral sentiment
    sentiment_cols = ['sentiment_score', 'vader_compound',
                      'textblob_polarity', 'sentiment_3day_avg', 'headline_count']
    for col in sentiment_cols:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0)

    print(f"Merged shape: {merged.shape}")
    print(f"Sentiment coverage: {(merged['headline_count'] > 0).sum()} / {len(merged)} days have news")
    return merged


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add daily return and price direction columns per company.
    price_direction is the ML classification target (1=up, 0=down).
    """
    print("Adding price features...")

    df = df.sort_values(['company', 'date']).reset_index(drop=True)

    # Daily return percentage
    df['daily_return'] = df.groupby('company')['close'].pct_change() * 100

    # Price direction — 1 if price went up, 0 if down
    df['price_direction'] = (df['daily_return'] > 0).astype(int)

    # Previous day sentiment — shift sentiment forward so we predict tomorrow
    df['sentiment_yesterday'] = df.groupby('company')['sentiment_score'].shift(1)
    df['sentiment_yesterday'] = df['sentiment_yesterday'].fillna(0)

    # Drop first row per company (no previous day to compare)
    df = df.dropna(subset=['daily_return'])
    df = df.reset_index(drop=True)

    print(f"Shape after adding price features: {df.shape}")
    print(f"Price direction distribution:\n{df['price_direction'].value_counts()}")
    return df


def clean_master(df: pd.DataFrame) -> pd.DataFrame:
    """Final cleaning — remove nulls, fix types, reorder columns."""
    print("Cleaning master DataFrame...")

    # Drop rows with missing close price
    df = df.dropna(subset=['close', 'open', 'high', 'low', 'volume'])

    # Ensure correct types
    df['date'] = pd.to_datetime(df['date'])
    df['volume'] = df['volume'].astype(float)

    # Reorder columns nicely
    core_cols = ['date', 'company', 'ticker', 'open', 'close', 'high', 'low', 'volume']
    price_cols = ['daily_return', 'price_direction']
    sentiment_cols = ['sentiment_score', 'sentiment_yesterday', 'sentiment_3day_avg',
                      'vader_compound', 'textblob_polarity', 'headline_count']

    final_cols = core_cols + price_cols + sentiment_cols
    df = df[final_cols]

    print(f"Final master shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    return df


def save_master(df: pd.DataFrame, filename: str = "master_df.csv") -> str:
    """Save master DataFrame to processed folder."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    filepath = os.path.join(PROCESSED_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Master DataFrame saved to: {filepath}")
    return filepath


def build_master() -> pd.DataFrame:
    """Master function — runs full preprocessing pipeline."""
    stock_df = load_stock_data()
    sentiment_df = load_sentiment_data()
    merged = merge_stock_sentiment(stock_df, sentiment_df)
    merged = add_price_features(merged)
    master = clean_master(merged)
    save_master(master)
    return master


if __name__ == "__main__":
    master = build_master()
    print("\nSample rows:")
    print(master.head(10).to_string())
    print(f"\nDate range: {master['date'].min()} to {master['date'].max()}")
    print(f"\nCompanies: {master['company'].unique()}")