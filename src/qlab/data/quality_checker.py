import pandas as pd
import polars as pl
import numpy as np
from datetime import datetime, timedelta, timezone
from data_fetcher import DataFetcher
from pandas_market_calendars import get_calendar

class QualityChecker:
    def __init__(self, fetcher=None):
        """
        Initialize QualityChecker with DataFetcher.
        Args:
            fetcher (DataFetcher): Instance for fetching data.
        """
        self.fetcher = fetcher or DataFetcher()
        self.valid_asset_classes = ["equities", "fx", "crypto", "commodities", "economic"]

    def check(self, ticker, asset_class="equities"):
        """
        Check data quality for a ticker.
        Args:
            ticker (str): Asset ticker (e.g., 'SPY').
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        Returns:
            dict: Quality report with completeness, consistency, accuracy, timeliness, and outliers.
        """
        if asset_class not in self.valid_asset_classes:
            return {"error": f"Invalid asset class. Choose from {self.valid_asset_classes}"}

        # Fetch data
        try:
            df = self.fetcher.get(ticker, asset_class=asset_class, use_earliest_if_unavailable=True)
        except ValueError as e:
            return {"error": f"Failed to fetch data for {ticker} ({asset_class}): {e}"}

        if df is None or df.empty:
            return {"error": f"No data available for {ticker} in {asset_class}"}

        # Ensure Date index is datetime and UTC
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        if df.index.tz is None:
            df.index = df.index.tz_localize('UTC')
        elif df.index.tz != timezone.utc:
            df.index = df.index.tz_convert('UTC')

        report = {
            "ticker": ticker,
            "asset_class": asset_class,
            "completeness": {},
            "consistency": {},
            "accuracy": {},
            "timeliness": {},
            "outliers": []
        }

        # Completeness: Check for missing dates and values
        if asset_class == "equities":
            # Use NYSE calendar for equities
            nyse = get_calendar('NYSE')
            expected_dates = nyse.valid_days(start_date=df.index.min(), end_date=df.index.max(), tz='UTC')
        else:
            # Use business days for other asset classes
            expected_dates = pd.date_range(start=df.index.min(), end=df.index.max(), freq='B', tz='UTC')
        missing_dates = expected_dates[~expected_dates.isin(df.index)]
        missing_values = df.isna().sum().to_dict()
        report["completeness"] = {
            "missing_dates": len(missing_dates),
            "missing_dates_list": missing_dates.tolist()[:10],  # Limit to 10 for brevity
            "missing_values": {col: count for col, count in missing_values.items() if count > 0}
        }

        # Consistency: Check data types and index
        expected_dtypes = {'Open': float, 'High': float, 'Low': float, 'Close': float, 'Adj Close': float, 'Volume': float}
        if asset_class == "economic":
            expected_dtypes = {ticker: float}
        dtype_issues = {col: str(df[col].dtype) for col in df.columns if col in expected_dtypes and not pd.api.types.is_numeric_dtype(df[col])}
        index_issues = not isinstance(df.index, pd.DatetimeIndex) or df.index.tz != timezone.utc
        report["consistency"] = {
            "dtype_issues": dtype_issues,
            "index_issues": "Non-datetime or non-UTC index" if index_issues else "OK"
        }

        # Accuracy: Check for negative or zero prices (non-economic data)
        accuracy_issues = {}
        if asset_class != "economic":
            for col in ['Open', 'High', 'Low', 'Close', 'Adj Close']:
                if col in df.columns:
                    negative_or_zero = df[col][df[col] <= 0]
                    if not negative_or_zero.empty:
                        accuracy_issues[col] = f"{len(negative_or_zero)} negative or zero values"
        report["accuracy"] = accuracy_issues or "OK"

        # Timeliness: Check if data is up-to-date
        today = datetime(2025, 10, 25)  # Current date: Saturday, October 25, 2025
        last_trading_day = today - timedelta(days=1)  # Friday, October 24, 2025
        last_trading_day = pd.Timestamp(last_trading_day).tz_localize('UTC')
        latest_data_date = df.index.max()
        report["timeliness"] = {
            "latest_date": latest_data_date,
            "is_current": latest_data_date >= last_trading_day,
            "days_behind": (last_trading_day - latest_data_date).days if latest_data_date < last_trading_day else 0
        }

        # Outliers: Detect extreme price changes
        if asset_class != "economic" and 'Close' in df.columns:
            returns = df['Close'].pct_change()
            rolling_std = returns.rolling(window=20).std()
            outliers = returns[returns.abs() > 5 * rolling_std].index
            report["outliers"] = outliers.tolist()[:10]  # Limit to 10 for brevity
        elif asset_class == "economic" and ticker in df.columns:
            changes = df[ticker].pct_change()
            rolling_std = changes.rolling(window=20).std()
            outliers = changes[changes.abs() > 5 * rolling_std].index
            report["outliers"] = outliers.tolist()[:10]
        else:
            report["outliers"] = []

        return report

    # ... (fix method remains unchanged)

    def fix(self, ticker, forward_fill=True, adjust_splits=True, asset_class="equities"):
        """
        Apply auto-fixes to data for a ticker.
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

        # Fetch data
        try:
            df = self.fetcher.get(ticker, asset_class=asset_class, use_earliest_if_unavailable=True)
        except ValueError as e:
            raise ValueError(f"Failed to fetch data for {ticker} ({asset_class}): {e}")

        if df is None or df.empty:
            raise ValueError(f"No data available for {ticker} in {asset_class}")

        # Convert to Polars for efficient processing
        df_pl = pl.from_pandas(df.reset_index())
        if 'index' in df_pl.columns or '__index_level_0__' in df_pl.columns:
            df_pl = df_pl.rename({'index': 'Date', '__index_level_0__': 'Date'})
        elif 'Date' not in df_pl.columns:
            raise ValueError(f"No 'Date' or index column found for {ticker}")

        # Normalize column names (handle MultiIndex artifacts)
        if isinstance(df_pl.columns, list) and any(col.startswith("('") for col in df_pl.columns):
            df_pl = df_pl.rename({col: col.split("'")[1] for col in df_pl.columns if col.startswith("('")})

        # Ensure Date is datetime and UTC
        df_pl = df_pl.with_columns(pl.col("Date").cast(pl.Datetime("us", "UTC")))

        # Remove duplicates
        df_pl = df_pl.unique(subset=["Date"], keep="last")

        # Convert back to Pandas for further processing
        df = df_pl.to_pandas().set_index("Date")

        # Adjust for splits/dividends (non-economic data)
        if adjust_splits and asset_class != "economic" and 'Adj Close' in df.columns and 'Close' in df.columns:
            adjustment_factor = df['Adj Close'] / df['Close']
            for col in ['Open', 'High', 'Low', 'Close']:
                if col in df.columns:
                    df[col] = df[col] * adjustment_factor
            if 'Volume' in df.columns:
                df['Volume'] = df['Volume'] / adjustment_factor

        # Forward fill missing values
        if forward_fill:
            if asset_class != "economic":
                df = df.ffill()
            else:
                df[ticker] = df[ticker].ffill()

        # Ensure numeric data types
        if asset_class != "economic":
            for col in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
        else:
            df[ticker] = pd.to_numeric(df[ticker], errors='coerce')

        # Remove rows with all NaN values (after fixes)
        df = df.dropna(how='all')

        # Note on corporate actions
        # Splits and dividends are handled via Adj Close. Other corporate actions (e.g., spin-offs, mergers)
        # require external data sources or manual adjustments, which are not implemented here.
        # Consider using a data provider like Bloomberg or FactSet for comprehensive corporate action data.

        return df

# Example usage
if __name__ == "__main__":
    fetcher = DataFetcher(fred_api_key='YOUR_FRED_API_KEY')  # Replace with actual key
    checker = QualityChecker(fetcher=fetcher)

    # Check data quality for SPY
    report = checker.check('SPY', asset_class="equities")
    print("\nQuality Report for SPY (equities):")
    print(report)

    # Fix data for SPY
    fixed_df = checker.fix('SPY', forward_fill=True, adjust_splits=True, asset_class="equities")
    print("\nFixed Data for SPY (equities) - First 5 Rows:")
    print(fixed_df.head())