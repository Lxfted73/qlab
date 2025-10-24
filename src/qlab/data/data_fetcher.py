import yfinance as yf
from fredapi import Fred
import pandas as pd
from datetime import datetime
from abc import ABC, abstractmethod
from ratelimit import limits, sleep_and_retry

class DataSource(ABC):
    @abstractmethod
    def get(self, ticker, start, asset_class):
        """
        Fetch data for a single ticker.
        Args:
            ticker (str): Asset or series ticker.
            start (str): Start date in 'YYYY-MM-DD'.
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        Returns:
            pandas.DataFrame: Historical data or None if not found.
        """
        pass

class YahooFinanceSource(DataSource):
    # Rate limit to 2 request per second
    @sleep_and_retry
    @limits(calls=2, period=1)
    def get(self, ticker, start, asset_class):
        try:
            data = yf.download(ticker, start=start, progress=False)
            return data if not data.empty else None
        except Exception as e:
            print(f"Yahoo Finance failed for {ticker} ({asset_class}): {e}")
            return None

class FredSource(DataSource):
    def __init__(self, fred_api_key):
        self.fred = Fred(api_key=fred_api_key) if fred_api_key else None
        if not self.fred:
            self._print_fred_info()

    def _print_fred_info(self):
        """Helper function to guide users to the FRED database and search functionality."""
        print("""
FRED Database: https://fred.stlouisfed.org
- Use the search bar at https://fred.stlouisfed.org to find economic data series.
- Example: Search for 'GDP' or 'Unemployment Rate' to get series IDs like 'GDP' or 'UNRATE'.
- Register for a free API key at https://fred.stlouisfed.org/docs/api/api_key.html (~1 minute).
- Use the key in DataFetcher(fred_api_key='your_key') and fetch with fetcher.get('GDP', asset_class='economic').
- Explore API docs at https://fred.stlouisfed.org/docs/api/fred/ for more details.
        """)

    def get(self, ticker, start, asset_class):
        if asset_class != "economic":
            return None  # FRED only handles economic data
        if not self.fred:
            print("FRED API key not provided. Visit https://fred.stlouisfed.org to get one.")
            return None
        try:
            data = self.fred.get_series(ticker, start_date=start)
            if not data.empty:
                return pd.DataFrame(data, columns=[ticker])
            return None
        except Exception as e:
            print(f"FRED failed for {ticker} ({asset_class}): {e}")
            return None

class DataFetcher:
    def __init__(self, fred_api_key=None):
        """
        Initialize DataFetcher with data sources and cache.
        Args:
            fred_api_key (str): Optional FRED API key.
        """
        self.valid_asset_classes = ["equities", "fx", "crypto", "commodities", "economic"]
        self.sources = [YahooFinanceSource()]
        if fred_api_key:
            self.sources.append(FredSource(fred_api_key))
        self.cache = {}  # In-memory cache
        self.cache_date = None  # Track last update date

    def get(self, ticker, start='2020-01-01', asset_class="equities"):
        """
        Fetch data for a single ticker from available sources.
        Args:
            ticker (str): Asset ticker (e.g., 'SPY', 'EURUSD=X', 'BTC-USD', 'GDP').
            start (str): Start date in 'YYYY-MM-DD'.
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        Returns:
            pandas.DataFrame: Historical data.
        Raises:
            ValueError: If no data is found or asset_class is invalid.
        """
        if asset_class not in self.valid_asset_classes:
            raise ValueError(f"Invalid asset class. Choose from {self.valid_asset_classes}")

        # Check cache
        today = datetime.now().date()
        cache_key = f"{asset_class}/{ticker}_{start}"
        if cache_key in self.cache and self.cache_date == today:
            return self.cache[cache_key]

        # Try each source
        for source in self.sources:
            data = source.get(ticker, start, asset_class)
            if data is not None:
                self.cache[cache_key] = data
                self.cache_date = today
                return data

        raise ValueError(f"No data found for {ticker} in {asset_class}")

    def get_multiple(self, tickers, start='2020-01-01', asset_class="equities"):
        """
        Fetch data for multiple tickers.
        Args:
            tickers (list): List of tickers (e.g., ['SPY', 'TLT', 'GLD']).
            start (str): Start date in 'YYYY-MM-DD'.
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        Returns:
            dict: Dictionary of ticker:DataFrame pairs.
        """
        if asset_class not in self.valid_asset_classes:
            raise ValueError(f"Invalid asset class. Choose from {self.valid_asset_classes}")

        result = {}
        for ticker in tickers:
            try:
                result[ticker] = self.get(ticker, start=start, asset_class=asset_class)
            except ValueError as e:
                print(f"Error fetching {ticker} ({asset_class}): {e}")
        return result

    def update_all(self):
        """
        Clear cache for daily update.
        """
        today = datetime.now().date()
        if self.cache_date != today:
            self.cache = {}
            self.cache_date = today
            print("Cache cleared for daily update.")

# Example usage
if __name__ == "__main__":
    from data_store import DataStore  # Import DataStore for persistence

    # Initialize DataFetcher and DataStore
    fetcher = DataFetcher(fred_api_key='YOUR_FRED_API_KEY')  # Replace with actual key
    store = DataStore()

    # List of ~50 diverse U.S. stocks for testing (S&P 500 components, various sectors)
    stock_tickers = [
        'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META',  # Tech
        'JPM', 'BAC', 'WFC', 'C', 'GS'          # Financials
        # 'JNJ', 'PFE', 'MRK', 'ABBV', 'BMY',      # Healthcare
        # 'XOM', 'CVX', 'COP', 'SLB', 'OXY',       # Energy
        # 'WMT', 'PG', 'KO', 'PEP', 'COST',        # Consumer Staples
        # 'NKE', 'MCD', 'SBUX', 'TGT', 'HD',       # Consumer Discretionary
        # 'BA', 'LMT', 'RTX', 'CAT', 'DE',         # Industrials
        # 'T', 'VZ', 'CMCSA', 'DIS', 'NFLX',       # Communication Services
        # 'UNP', 'UPS', 'FDX', 'CSX', 'NSC',       # Transportation
        # 'MMM', 'GE', 'HON', 'DOW', 'DD'          # Materials/Industrials
    ]

    # Fetch multiple stocks from 2000 onward with rate limiting
    print("Fetching ~50 stocks from 2000 onward (rate-limited to 1 request/second)...")
    data = fetcher.get_multiple(tickers=stock_tickers, start='2000-01-01', asset_class="equities")

    # Store data and cache it
    for ticker, df in data.items():
        print(f"\nStoring {ticker} (equities) Data:")
        print(df.head())
        store.write(ticker, df, asset_class="equities")  # Persist to DataStore

    # Verify a sample query from DataStore
    sample_tickers = ['AAPL', 'JPM', 'JNJ']  # Check a few for brevity
    for ticker in sample_tickers:
        result = store.query(ticker, start='2000-01-01', end='2000-12-31', asset_class="equities")
        print(f"\nQueried {ticker} (equities) Data (2000):")
        print(result.head())

    # Trigger daily update
    fetcher.update_all()