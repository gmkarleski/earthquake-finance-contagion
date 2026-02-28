"""
01_fetch_data.py — Download S&P 500 daily data and USGS earthquake catalogs.

Outputs:
    data/sp500_daily.csv
    data/earthquake_{event_key}.csv  (one per mainshock)

Runtime: ~30s (network-dependent)
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from core import DATA_DIR, RESULTS_DIR, CRASH_EPISODES, EARTHQUAKE_EVENTS, save_json

# ---------------------------------------------------------------------------
# 1. S&P 500 daily data
# ---------------------------------------------------------------------------

def fetch_sp500():
    """Download S&P 500 daily data via yfinance."""
    import yfinance as yf

    print("Fetching S&P 500 daily data...")
    ticker = yf.Ticker("^GSPC")
    df = ticker.history(start="1985-01-01", end="2024-01-01", auto_adjust=True)

    # Keep only what we need
    df = df[['Close']].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = 'Date'

    # Compute log returns
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    df = df.dropna()

    outpath = DATA_DIR / "sp500_daily.csv"
    df.to_csv(outpath)
    print(f"  Saved {len(df)} trading days to {outpath}")
    print(f"  Date range: {df.index[0].date()} to {df.index[-1].date()}")

    return df


# ---------------------------------------------------------------------------
# 2. USGS earthquake catalogs
# ---------------------------------------------------------------------------

def fetch_earthquake_catalog(event_key, event_info):
    """
    Query USGS FDSN event API for aftershocks of a given mainshock.

    Uses a circular spatial query centered on the mainshock epicenter.
    """
    print(f"\nFetching earthquake catalog: {event_info['label']}...")

    start_date = event_info['date']
    end_date = (
        datetime.strptime(start_date, "%Y-%m-%d")
        + timedelta(days=event_info['days_after'])
    ).strftime("%Y-%m-%d")

    params = {
        'format': 'csv',
        'starttime': start_date,
        'endtime': end_date,
        'latitude': event_info['lat'],
        'longitude': event_info['lon'],
        'maxradiuskm': event_info['radius_km'],
        'minmagnitude': event_info['min_magnitude'],
        'orderby': 'time-asc',
    }

    url = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    response = requests.get(url, params=params, timeout=60)

    if response.status_code != 200:
        print(f"  ERROR: HTTP {response.status_code}")
        print(f"  URL: {response.url}")
        return None

    # Parse CSV response
    from io import StringIO
    df = pd.read_csv(StringIO(response.text))

    # Keep essential columns
    df = df[['time', 'latitude', 'longitude', 'depth', 'mag']].copy()
    df['time'] = pd.to_datetime(df['time'], utc=True).dt.tz_localize(None)
    df = df.sort_values('time').reset_index(drop=True)

    # Compute days since mainshock
    mainshock_time = pd.to_datetime(event_info['date'])
    df['days_since_mainshock'] = (
        (df['time'] - mainshock_time).dt.total_seconds() / 86400
    )

    # Remove the mainshock itself (first event, usually within ~0.01 days)
    # Keep events strictly after day 0
    df = df[df['days_since_mainshock'] > 0.001].reset_index(drop=True)

    outpath = DATA_DIR / f"earthquake_{event_key}.csv"
    df.to_csv(outpath, index=False)
    print(f"  Saved {len(df)} aftershocks to {outpath}")
    print(f"  Magnitude range: {df['mag'].min():.1f} to {df['mag'].max():.1f}")
    print(f"  Time span: {df['days_since_mainshock'].min():.3f} to "
          f"{df['days_since_mainshock'].max():.1f} days")

    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1: DATA ACQUISITION")
    print("=" * 60)

    # Financial data
    sp500 = fetch_sp500()

    # Earthquake catalogs
    eq_summary = {}
    for key, info in EARTHQUAKE_EVENTS.items():
        df = fetch_earthquake_catalog(key, info)
        if df is not None:
            eq_summary[key] = {
                'label': info['label'],
                'n_aftershocks': len(df),
                'min_mag': float(df['mag'].min()),
                'max_mag': float(df['mag'].max()),
            }

    # Save summary
    save_json(eq_summary, RESULTS_DIR / "data_acquisition_summary.json")

    print("\n" + "=" * 60)
    print("DATA ACQUISITION COMPLETE")
    print("=" * 60)
