"""Simple data cleaning / preprocessing for fetched news JSON.

Reads a news JSON file (default: reports/RELIANCE_news.json), shows a small
"before" preview, applies cleaning steps (normalize keys, parse dates,
extract domain, deduplicate, drop rows missing title/url, compute credibility),
and writes cleaned CSV/JSON outputs to the reports/ folder.

Run: python3 scripts/clean_news.py [path/to/news.json]
"""
import json
import os
import re
import sys
from urllib.parse import urlparse

import pandas as pd

# Avoid importing project internals to keep this script standalone in different
# execution environments. Re-implement a small credibility heuristic here.

def _compute_source_credibility(article: dict) -> float:
    import re
    url = article.get('url', '') or article.get('link', '') or ''
    domain = ''
    if url:
        m = re.search(r"https?://([^/]+)/?", url)
        if m:
            domain = m.group(1).lower()

    reputable = ['reuters.com', 'bloomberg.com', 'wsj.com', 'ft.com', 'thehindu.com', 'timesofindia.indiatimes.com', 'economictimes.indiatimes.com', 'business-standard.com', 'livemint.com', 'ndtv.com']
    low_quality_indicators = ['blog', 'press', 'pressrelease', 'submit', 'advert', 'sponsored']

    score = 0.5
    if any(d in domain for d in reputable):
        score = 0.95
    elif domain.endswith('.gov') or domain.endswith('.org'):
        score = 0.85
    elif domain:
        if any(ind in domain for ind in low_quality_indicators):
            score = 0.2
        elif len(domain.split('.')) >= 3 and any(len(part) > 20 for part in domain.split('.')):
            score = 0.2
        else:
            score = 0.6
    else:
        score = 0.4

    headline = (article.get('title') or article.get('headline') or '').lower()
    sensational = ['shocking', 'surge', 'crash', 'boom', 'miracle', 'secret', 'exposed', "you won't believe", 'must read']
    if any(w in headline for w in sensational):
        score = max(0.0, score - 0.25)

    return float(max(0.0, min(1.0, score)))


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def normalize_article(article: dict) -> dict:
    # Flatten common keys into a predictable schema
    out = {}
    # Titles
    out['title'] = article.get('title') or article.get('headline') or article.get('name') or ''
    out['description'] = article.get('description') or article.get('summary') or article.get('snippet') or ''
    # Published date - various possible keys
    for k in ('published date', 'published', 'publishedAt', 'published_date', 'pubDate', 'date', 'time'):
        if k in article and article[k]:
            out['published_raw'] = article[k]
            break
    else:
        out['published_raw'] = article.get('pubDate') or article.get('published') or None

    # URL / link
    out['url'] = article.get('url') or article.get('link') or article.get('source_url') or article.get('news_url') or ''

    # Publisher/source title if available
    publisher = article.get('publisher') or article.get('source') or article.get('media') or {}
    if isinstance(publisher, dict):
        out['publisher'] = publisher.get('title') or publisher.get('name') or ''
    else:
        out['publisher'] = publisher or article.get('source') or ''

    # Keep original object for debugging
    out['raw'] = article

    # Short sanitized headline for quick viewing
    out['title_short'] = (out['title'] or '')[:200]

    return out


def extract_domain(url: str) -> str:
    try:
        parsed = urlparse(url)
        return parsed.netloc.lower()
    except Exception:
        return ''


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Parse published dates
    df['published_dt'] = pd.to_datetime(df['published_raw'], errors='coerce', utc=True)
    df['published_str'] = df['published_dt'].dt.strftime('%Y-%m-%d %H:%M:%S %Z')

    # Extract domain
    df['domain'] = df['url'].fillna('').apply(extract_domain)

    # Compute credibility using the project's heuristic
    def cred_from_row(row):
        try:
            return float(_compute_source_credibility(row.get('raw', {}) or {}))
        except Exception:
            return 0.0

    df['credibility'] = df.apply(cred_from_row, axis=1)

    # Clean title and description whitespace
    df['title_clean'] = df['title'].fillna('').astype(str).str.strip().str.replace(r'\s+', ' ', regex=True)
    df['description_clean'] = df['description'].fillna('').astype(str).str.strip().str.replace(r'\s+', ' ', regex=True)

    # Drop duplicates (by url if present, else by title)
    before = len(df)
    if df['url'].notna().any():
        df = df.drop_duplicates(subset=['url'], keep='first')
    df = df.drop_duplicates(subset=['title_clean'], keep='first')

    # Drop rows missing both title and url
    df = df[~((df['title_clean'] == '') & (df['url'] == ''))].copy()

    after = len(df)
    df.attrs['rows_before'] = before
    df.attrs['rows_after'] = after

    return df


def main():
    in_path = sys.argv[1] if len(sys.argv) > 1 else 'reports/RELIANCE_news.json'
    if not os.path.exists(in_path):
        print(f"Input file not found: {in_path}")
        sys.exit(1)

    data = load_json(in_path)
    if not isinstance(data, list):
        # some feeds wrap items in a dict under 'articles' or similar
        if isinstance(data, dict) and 'articles' in data and isinstance(data['articles'], list):
            data = data['articles']

    # Normalize articles
    normalized = [normalize_article(a) for a in data]
    df_before = pd.DataFrame(normalized)

    # Save a before CSV for screenshot
    os.makedirs('reports', exist_ok=True)
    before_csv = os.path.join('reports', 'RELIANCE_news_before.csv')
    df_before.to_csv(before_csv, index=False)
    print(f"Saved before-cleaning CSV to: {before_csv}")
    print('\n--- BEFORE (first 10 rows) ---')
    print(df_before[['title_short', 'published_raw', 'url', 'publisher']].head(10).to_string(index=False))

    # Clean
    df_clean = clean_dataframe(df_before)

    # Save cleaned outputs
    cleaned_csv = os.path.join('reports', 'RELIANCE_news_cleaned.csv')
    cleaned_json = os.path.join('reports', 'RELIANCE_news_cleaned.json')
    df_clean.to_csv(cleaned_csv, index=False)
    df_clean.drop(columns=['raw'], errors='ignore').to_json(cleaned_json, orient='records', force_ascii=False, indent=2)

    print(f"\nSaved cleaned CSV to: {cleaned_csv}")
    print(f"Saved cleaned JSON to: {cleaned_json}")

    rows_before = df_before.shape[0]
    rows_after = df_clean.shape[0]
    print(f"\nRows before: {rows_before}  Rows after: {rows_after}  Removed: {rows_before - rows_after}")

    print('\n--- AFTER (first 10 rows) ---')
    cols = ['title_clean', 'published_str', 'domain', 'credibility', 'url', 'publisher']
    print(df_clean[cols].head(10).to_string(index=False))


if __name__ == '__main__':
    main()
