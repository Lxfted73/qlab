import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from data_fetcher import DataFetcher
from data_store import DataStore

class QualityChecker:
    def __init__(self, fetcher=None, store=None):
        """
        Initialize QualityChecker with DataFetcher and DataStore.
        Args:
            fetcher (DataFetcher): Instance for fetching data.
            store (DataStore): Instance for storing/retrieving data.
        """
        self.fetcher = fetcher or DataFetcher()
        self.store = store or DataStore()
        self.valid_asset_classes = ["equities", "fx", "crypto", "commodities", "economic"]

    def check(self, ticker, asset_class="equities"):
        """
        Check data quality for a ticker.
        Args:
            ticker (str): Asset ticker (e.g., 'SPY').
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        Returns:
            dict: Report on completeness, consistency, accuracy, timeliness, outliers.
        """
        if asset_class not in self.valid_asset_classes:
            raise ValueError(f"Invalid asset class. Choose from {self.valid_asset_classes}")

        # Try to get data from DataStore, fallback to DataFetcher
        try:
            # Query recent data (e.g., last 5 years for efficiency)
            df = self.store.query(ticker, start='2020-01-01', end='2025-12-31', asset_class=asset_class)
        except ValueError:
            try:
                df = self.fetcher.get(ticker, start='2020-01-01', asset_class=asset_class)
            except ValueError as e:
                return {"error": f"No data found for {ticker} in {asset_class}: {e}"}

        report = {
            "ticker": ticker,
            "asset_class": asset_class,
            "completeness": {},
            "consistency": {},
            "accuracy": {},
            "timeliness": {},
            "outliers": {}
        }

        # Completeness: Check missing dates and values
        expected_dates = pd.date_range(start=df.index.min(), end=df.index.max(), freq='B')  # Business days
        missing_dates = expected_dates[~expected_dates.isin(df.index)]
        report["completeness"]["missing_dates"] = len(missing_dates)
        report["completeness"]["missing_values"] = df.isna().sum().to_dict()

        # Consistency: Check columns and data types
        expected_columns = ['Open', 'High', 'Low', 'Close', 'Volume'] if asset_class != 'economic' else [ticker]
        report["consistency"]["missing_columns"] = [col for col in expected_columns if col not in df.columns]
        report["consistency"]["data_types"] = df.dtypes.to_dict()

        # Accuracy: Check price relationships and volume
        if asset_class != 'economic':
            report["accuracy"]["negative_prices"] = (df[['Open', 'High', 'Low', 'Close']] < 0).sum().to_dict()
            report["accuracy"]["invalid_high_low"] = ((df['High'] < df['Low']) | (df['Close'] > df['High']) | (df['Close'] < df['Low'])).sum()
            report["accuracy"]["negative_volume"] = (df['Volume'] < 0).sum()
        else:
            report["accuracy"]["negative_values"] = (df[ticker] < 0).sum()

        # Timeliness: Check if data is recent (within 1 trading day as of Oct 24, 2025)
        last_date = df.index.max()
        today = datetime(2025, 10, 24)
        last_trading_day = today - timedelta(days=1) if today.weekday() >= 5 else today
        report["timeliness"]["last_date"] = last_date
        report["timeliness"]["is_recent"] = last_date >= pd.Timestamp(last_trading_day)

        # Outliers: Detect extreme price/volume changes (e.g., >5 std devs)
        if asset_class != 'economic':
            returns = df['Close'].pct_change()
            rolling_std = returns.rolling(window=20).std()
            report["outliers"]["extreme_returns"] = (returns.abs() > 5 * rolling_std).sum()
            volume_std = df['Volume'].rolling(window=20).std()
            report["outliers"]["extreme_volume"] = (df['Volume'] > 5 * volume_std).sum()
        else:
            changes = df[ticker].pct_change()
            rolling_std = changes.rolling(window=20).std()
            report["outliers"]["extreme_changes"] = (changes.abs() > 5 * rolling_std).sum()

        return report

    def fix(self, ticker, forward_fill=True, adjust_splits=True, asset_class="equities"):
        """
        Fix data quality issues for a ticker.
        Args:
            ticker (str): Asset ticker (e.g., 'SPY').
            forward_fill (bool): Fill missing values using forward fill.
            adjust_splits (bool): Adjust prices for splits/dividends using Adj Close.
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        Returns:
            pandas.DataFrame: Fixed DataFrame.
        """
        if asset_class not in self.valid_asset_classes:
            raise ValueError(f"Invalid asset class. Choose from {self.valid_asset_classes}")

        # Try to get data from DataStore, fallback to DataFetcher
        try:
            df = self.store.query(ticker, start='2000-01-01', end='2025-12-31', asset_class=asset_class)
        except ValueError:
            try:
                df = self.fetcher.get(ticker, start='2000-01-01', asset_class=asset_class)
            except ValueError as e:
                raise ValueError(f"No data found for {ticker} in {asset_class}: {e}")

        # Normalize columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] if col[1] == '' else col[0] for col in df.columns]

        # Remove duplicates
        df = df[~df.index.duplicated(keep='first')]

        # Standardize timezone to UTC
        if df.index.tz is None:
            df.index = df.index.tz_localize('UTC')
        else:
            df.index = df.index.tz_convert('UTC')

        # Forward fill missing values
        if forward_fill:
            df = df.ffill()

        # Adjust for splits/dividends (equities, fx, crypto, commodities)
        if adjust_splits and asset_class != 'economic' and 'Adj Close' in df.columns:
            adjustment_factor = df['Adj Close'] / df['Close']
            for col in ['Open', 'High', 'Low', 'Close']:
                df[col] = df[col] * adjustment_factor
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

        # Reindex to fill missing dates (business days)
        expected_dates = pd.date_range(start=df.index.min(), end=df.index.max(), freq='B', tz='UTC')
        df = df.reindex(expected_dates, method='ffill' if forward_fill else None)

        # Save fixed data to DataStore
        self.store.write(ticker, df, asset_class=asset_class)

        return df

# Example usage
if __name__ == "__main__":
    fetcher = DataFetcher(fred_api_key='YOUR_FRED_API_KEY')  # Replace with actual key
    store = DataStore()
    checker = QualityChecker(fetcher=fetcher, store=store)

    # Check data quality for SPY
    report = checker.check('SPY', asset_class="equities")
    print("Quality Check Report for SPY:")
    for key, value in report.items():
        print(f"{key}: {value}")

    # Fix data issues for SPY
    fixed_df = checker.fix('SPY', forward_fill=True, adjust_splits=True, asset_class="equities")
    print("\nFixed SPY Data (first 5 rows):")
    print(fixed_df.head())