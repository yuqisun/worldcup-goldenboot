"""Scrape player stats from Wikipedia — debug version to find correct tables"""
import requests
import pandas as pd
from io import StringIO
import sys

sys.stdout.reconfigure(encoding='utf-8')
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

# Test with Mbappé
url = 'https://en.wikipedia.org/wiki/Kylian_Mbapp%C3%A9'
resp = requests.get(url, headers=HEADERS, timeout=15)
tables = pd.read_html(StringIO(resp.text))

print(f"Total tables: {len(tables)}\n")
for i, t in enumerate(tables):
    # Flatten multi-level columns
    if isinstance(t.columns, pd.MultiIndex):
        cols = [' | '.join([str(c) for c in col if 'Unnamed' not in str(c)]) for col in t.columns]
    else:
        cols = [str(c) for c in t.columns]
    
    col_str = ' '.join(cols).lower()
    has_apps = 'apps' in col_str
    has_goals = 'goals' in col_str
    has_season = 'season' in col_str or 'year' in col_str
    
    if has_apps and has_goals:
        print(f"Table {i}: APPS+GOALS {'SEASON' if has_season else ''}")
        print(f"  Columns: {cols[:6]}")
        print(f"  Shape: {t.shape}")
        # Print last 3 rows
        last_rows = t.tail(3)
        for _, row in last_rows.iterrows():
            vals = [str(v)[:30] for v in row.iloc[:6]]
            print(f"  -> {vals}")
        print()
