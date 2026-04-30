# src/stock_data.py — Fetches historical stock price data from Yahoo Finance

import yfinance as yf
import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import COMPANIES, START_DATE, END_DATE, RAW_DIR


def fetch_single_stock(ticker: str, name: str) -> pd.DataFrame:
    """Download price data for one company and return as DataFrame."""
    print(f"  Fetching {name} ({ticker})...")
    
    df = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)
    
    if df.empty:
        print(f"  WARNING: No data returned for {name}")
        return pd.DataFrame()
    
    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df = df.reset_index()
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    df['company'] = name
    df['ticker'] = ticker
    
    return df


def fetch_all_stocks() -> pd.DataFrame:
    """Download price data for all companies and combine into one DataFrame."""
    print("Fetching stock data for all companies...")
    
    all_data = []
    
    for name, ticker in COMPANIES.items():
        df = fetch_single_stock(ticker, name)
        if not df.empty:
            all_data.append(df)
    
    if not all_data:
        raise ValueError("No stock data was fetched. Check your internet connection.")
    
    combined = pd.concat(all_data, ignore_index=True)
    combined['date'] = pd.to_datetime(combined['date'])
    combined = combined.sort_values(['company', 'date']).reset_index(drop=True)
    
    print(f"Total rows fetched: {len(combined)}")
    return combined


def save_stock_data(df: pd.DataFrame, filename: str = "raw_stock_data.csv") -> str:
    """Save raw stock data to the data/raw folder."""
    os.makedirs(RAW_DIR, exist_ok=True)
    filepath = os.path.join(RAW_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Stock data saved to: {filepath}")
    return filepath


def load_stock_data(filename: str = "raw_stock_data.csv") -> pd.DataFrame:
    """Load previously saved stock data."""
    filepath = os.path.join(RAW_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Stock data not found at {filepath}. Run fetch_all_stocks() first.")
    return pd.read_csv(filepath, parse_dates=['date'])


if __name__ == "__main__":
    df = fetch_all_stocks()
    save_stock_data(df)
    print(df.head(10))
    print(f"\nShape: {df.shape}")
    print(f"\nCompanies: {df['company'].unique()}")
    print(f"\nDate range: {df['date'].min()} to {df['date'].max()}")