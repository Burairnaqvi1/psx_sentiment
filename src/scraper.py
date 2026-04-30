# src/scraper.py — Scrapes business headlines from Dawn.com using BeautifulSoup

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime

from config import DAWN_URL, SCRAPE_HEADERS, RAW_DIR, COMPANIES, COMPANY_ALIASES

def scrape_dawn_headlines(pages: int = 5) -> pd.DataFrame:
    """
    Scrape business headlines from Dawn.com.
    Tries multiple pages to collect as many headlines as possible.
    """
    print("Attempting to scrape Dawn Business headlines...")
    
    all_headlines = []
    base_url = "https://www.dawn.com/business"
    
    for page in range(1, pages + 1):
        try:
            url = base_url if page == 1 else f"{base_url}?page={page}"
            print(f"  Scraping page {page}: {url}")
            
            response = requests.get(url, headers=SCRAPE_HEADERS, timeout=10)
            
            if response.status_code != 200:
                print(f"  Page {page} returned status {response.status_code}, skipping.")
                continue
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Dawn uses article tags with these classes for headlines
            articles = soup.find_all('article')
            
            for article in articles:
                headline_tag = article.find(['h2', 'h3', 'h4'])
                if headline_tag:
                    headline = headline_tag.get_text(strip=True)
                    
                    # Try to get date if available
                    date_tag = article.find('span', class_=lambda x: x and 'date' in x.lower())
                    date_str = date_tag.get_text(strip=True) if date_tag else None
                    
                    if headline:
                        all_headlines.append({
                            'headline': headline,
                            'date_raw': date_str,
                            'source': 'Dawn Business',
                            'scraped_at': datetime.now().strftime('%Y-%m-%d')
                        })
        
        except requests.exceptions.RequestException as e:
            print(f"  Connection error on page {page}: {e}")
            continue
    
    if not all_headlines:
        print("  No headlines scraped from Dawn.")
        return pd.DataFrame()
    
    df = pd.DataFrame(all_headlines)
    df = df.drop_duplicates(subset='headline')
    print(f"  Scraped {len(df)} unique headlines from Dawn.")
    return df


def tag_company(headline: str) -> str:
    """Tag a headline with a company name using aliases."""
    headline_lower = headline.lower()
    for company, aliases in COMPANY_ALIASES.items():
        for alias in aliases:
            if alias in headline_lower:
                return company
    return "GENERAL"


def load_fallback_sentiment(filepath: str) -> pd.DataFrame:
    """
    Load a pre-collected sentiment CSV from Kaggle as fallback.
    Expected columns: date, headline, company (optional)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fallback dataset not found at: {filepath}")
    
    print(f"Loading fallback sentiment dataset from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} rows.")
    return df


def save_headlines(df: pd.DataFrame, filename: str = "raw_headlines.csv") -> str:
    """Save scraped headlines to data/raw folder."""
    os.makedirs(RAW_DIR, exist_ok=True)
    filepath = os.path.join(RAW_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Headlines saved to: {filepath}")
    return filepath


def get_headlines(pages: int = 5) -> pd.DataFrame:
    """
    Master function — tries Dawn scraping first, falls back gracefully.
    Always returns a DataFrame with at least a 'headline' column.
    """
    df = scrape_dawn_headlines(pages=pages)
    
    if df.empty or len(df) < 10:
        print("\nScraping returned too few results.")
        print(">>> FALLBACK: Please download a Kaggle financial news dataset")
        print(">>> and place it at: data/raw/fallback_news.csv")
        print(">>> Then call load_fallback_sentiment('data/raw/fallback_news.csv')")
        return df
    
    # Tag each headline with company name
    df['company'] = df['headline'].apply(tag_company)
    save_headlines(df)
    return df

def load_and_filter_kaggle(filepath: str = "data/raw/analyst_ratings_processed.csv") -> pd.DataFrame:
    """
    Load Kaggle dataset and filter for finance-relevant headlines
    that loosely map to our PSX companies by sector keywords.
    """
    print("Loading Kaggle dataset...")
    
    df = pd.read_csv(filepath, usecols=['title', 'date', 'stock'])
    df = df.rename(columns={'title': 'headline'})
    df = df.dropna(subset=['headline', 'date'])
    
    print(f"  Total rows loaded: {len(df)}")
    
    # Keywords that map to our PSX company sectors
    sector_keywords = {
        "OGDC": ["oil", "gas", "petroleum", "crude", "energy", "drilling", "ogdc"],
        "HBL":  ["bank", "banking", "habib", "financial", "lending", "credit"],
        "PSO":  ["state oil", "pso", "fuel", "petrol", "refinery", "downstream"],
        "MCB":  ["mcb", "muslim commercial", "commercial bank", "retail bank"],
        "ENGRO": ["engro", "fertilizer", "fertiliser", "urea", "polymer", "chemical"]
    }
    
    def tag_kaggle_company(headline: str) -> str:
        headline_lower = headline.lower()
        for company, keywords in sector_keywords.items():
            for kw in keywords:
                if kw in headline_lower:
                    return company
        return None  # None means not relevant — we drop these
    
    print("  Filtering for relevant headlines...")
    df['company'] = df['headline'].apply(tag_kaggle_company)
    df = df[df['company'].notna()].copy()
    
    # Clean date column
    df['date'] = pd.to_datetime(df['date'], utc=True).dt.tz_localize(None)
    df['date'] = df['date'].dt.normalize()  # keep date only, drop time
    
    # Filter to our date range
    df = df[(df['date'] >= '2020-01-01') & (df['date'] <= '2024-12-31')]
    df['source'] = 'Kaggle'
    df = df[['headline', 'date', 'company', 'source']]
    df = df.drop_duplicates(subset='headline')
    df = df.reset_index(drop=True)
    
    print(f"  Relevant headlines after filtering: {len(df)}")
    print(f"  Company distribution:")
    print(df['company'].value_counts())
    
    # Save filtered version
    out_path = os.path.join(RAW_DIR, "kaggle_filtered_news.csv")
    df.to_csv(out_path, index=False)
    print(f"  Saved filtered news to: {out_path}")
    
    return df
if __name__ == "__main__":
    df = get_headlines(pages=3)
    
    if not df.empty:
        print(f"\nSample headlines:")
        print(df[['headline', 'company']].head(10))
        print(f"\nCompany distribution:")
        print(df['company'].value_counts())