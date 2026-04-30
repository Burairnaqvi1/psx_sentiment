# config.py — Central configuration for PSX Sentiment Project

import os

# --- Companies ---
COMPANIES = {
    "OGDC":  "OGDC.KA",
    "HBL":   "HBL.KA",
    "PSO":   "PSO.KA",
    "MCB":   "MCB.KA",
    "ENGRO": "ENGRO.KA"
}

# --- Company name aliases for news tagging ---
COMPANY_ALIASES = {
    "OGDC":  ["ogdc", "ogdcl", "oil and gas", "oil & gas development"],
    "HBL":   ["hbl", "habib bank", "habib"],
    "PSO":   ["pso", "pakistan state oil", "state oil"],
    "MCB":   ["mcb", "muslim commercial", "muslim commercial bank"],
    "ENGRO": ["engro", "engro fertilizer", "engro polymer"]
}

# --- Date Range ---
START_DATE = "2020-01-01"
END_DATE   = "2024-12-31"

# --- Paths ---
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
RAW_DIR        = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR  = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR     = os.path.join(BASE_DIR, "models")

# --- Scraping ---
DAWN_URL = "https://www.dawn.com/business"
SCRAPE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

# --- ML Settings ---
TRAIN_CUTOFF = "2023-01-01"
RANDOM_STATE = 42