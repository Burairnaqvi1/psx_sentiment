# src/sentiment.py — Sentiment scoring using VADER and TextBlob

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from config import RAW_DIR, PROCESSED_DIR


def get_vader_sentiment(text: str) -> dict:
    """
    Score a single headline using VADER.
    Returns compound score (-1 to +1) and labels.
    """
    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(text)
    
    compound = scores['compound']
    
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    
    return {
        'vader_compound': compound,
        'vader_pos': scores['pos'],
        'vader_neg': scores['neg'],
        'vader_neu': scores['neu'],
        'vader_label': label
    }


def get_textblob_sentiment(text: str) -> dict:
    """
    Score a single headline using TextBlob.
    Returns polarity (-1 to +1) and subjectivity (0 to 1).
    """
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    if polarity > 0.05:
        label = "positive"
    elif polarity < -0.05:
        label = "negative"
    else:
        label = "neutral"
    
    return {
        'textblob_polarity': polarity,
        'textblob_subjectivity': subjectivity,
        'textblob_label': label
    }


def score_headlines(df: pd.DataFrame, text_col: str = 'headline') -> pd.DataFrame:
    """
    Apply both VADER and TextBlob scoring to a DataFrame of headlines.
    Returns DataFrame with new sentiment columns added.
    """
    print(f"Scoring {len(df)} headlines with VADER and TextBlob...")
    
    vader_results = df[text_col].apply(get_vader_sentiment)
    textblob_results = df[text_col].apply(get_textblob_sentiment)
    
    vader_df = pd.DataFrame(vader_results.tolist())
    textblob_df = pd.DataFrame(textblob_results.tolist())
    
    df = df.reset_index(drop=True)
    df = pd.concat([df, vader_df, textblob_df], axis=1)
    
    # Combined sentiment score — average of both
    df['sentiment_score'] = (df['vader_compound'] + df['textblob_polarity']) / 2
    
    print("  Scoring complete.")
    print(f"  Sentiment distribution (VADER):")
    print(df['vader_label'].value_counts())
    
    return df


def aggregate_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate headline-level sentiment to daily sentiment per company.
    This is what we merge with stock price data.
    """
    print("Aggregating sentiment to daily level per company...")
    
    df['date'] = pd.to_datetime(df['date'])
    
    daily = df.groupby(['date', 'company']).agg(
        sentiment_score=('sentiment_score', 'mean'),
        vader_compound=('vader_compound', 'mean'),
        textblob_polarity=('textblob_polarity', 'mean'),
        headline_count=('headline', 'count')
    ).reset_index()
    
    # Rolling 3-day sentiment average per company
    daily = daily.sort_values(['company', 'date'])
    daily['sentiment_3day_avg'] = (
        daily.groupby('company')['sentiment_score']
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )
    
    print(f"  Daily sentiment rows: {len(daily)}")
    return daily


def save_sentiment(df: pd.DataFrame, filename: str = "sentiment_scores.csv") -> str:
    """Save scored headlines to processed folder."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    filepath = os.path.join(PROCESSED_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Sentiment scores saved to: {filepath}")
    return filepath


def load_and_score_all() -> tuple:
    """
    Master function — loads Kaggle filtered news + Dawn headlines,
    combines them, scores sentiment, aggregates daily.
    Returns (scored_df, daily_df)
    """
    kaggle_path = os.path.join(RAW_DIR, "kaggle_filtered_news.csv")
    dawn_path = os.path.join(RAW_DIR, "raw_headlines.csv")
    
    dfs = []
    
    if os.path.exists(kaggle_path):
        kaggle_df = pd.read_csv(kaggle_path, parse_dates=['date'])
        dfs.append(kaggle_df)
        print(f"Loaded Kaggle news: {len(kaggle_df)} rows")
    
    if os.path.exists(dawn_path):
        dawn_df = pd.read_csv(dawn_path)
        dawn_df = dawn_df[dawn_df['company'] != 'GENERAL'].copy()
        dawn_df['date'] = pd.to_datetime(dawn_df['scraped_at'])
        dawn_df = dawn_df[['headline', 'date', 'company']]
        dawn_df['source'] = 'Dawn'
        dfs.append(dawn_df)
        print(f"Loaded Dawn news: {len(dawn_df)} rows (company-tagged only)")
    
    if not dfs:
        raise FileNotFoundError("No news data found. Run scraper.py first.")
    
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset='headline')
    print(f"Combined news total: {len(combined)} rows")
    
    scored = score_headlines(combined)
    daily = aggregate_daily_sentiment(scored)
    
    save_sentiment(daily, "daily_sentiment.csv")
    save_sentiment(scored, "all_scored_headlines.csv")
    
    return scored, daily


if __name__ == "__main__":
    scored, daily = load_and_score_all()
    print("\nSample daily sentiment:")
    print(daily.head(10))
    print(f"\nShape: {daily.shape}")