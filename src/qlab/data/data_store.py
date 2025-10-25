import pandas as pd
import polars as pl
import os
from datetime import datetime
import pyarrow.parquet as pq
import pyarrow as pa

class DataStore:
    def __init__(self, storage_path="./data"):
        """
        Initialize DataStore with paths for HDF5 and Parquet storage, and Polars cache.
        Args:
            storage_path (str): Base directory for storage.
        """
        self.storage_path = storage_path
        self.asset_classes = ["equities", "fx", "crypto", "commodities", "economic"]
        
        # Create directories for each asset class
        self.raw_paths = {}
        self.processed_paths = {}
        for asset_class in self.asset_classes:
            self.raw_paths[asset_class] = os.path.join(storage_path, "raw", asset_class)
            self.processed_paths[asset_class] = os.path.join(storage_path, "processed", asset_class)
            os.makedirs(self.raw_paths[asset_class], exist_ok=True)
            os.makedirs(self.processed_paths[asset_class], exist_ok=True)
        
        self.cache = {}  # Polars DataFrame cache {asset_class/ticker: pl.DataFrame}

    def _normalize_columns(self, df):
        """Flatten multi-level columns to single-level (e.g., ('Close', 'AAPL') -> 'Close')."""
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]  # Use first level (e.g., 'Close')
        return df

    def write(self, ticker, df, asset_class="equities"):
        """
        Write DataFrame to storage (HDF5 and Parquet) and update Polars cache.
        Args:
            ticker (str): Asset ticker (e.g., 'SPY', 'EURUSD=X', 'BTC-USD').
            df (pandas.DataFrame): DataFrame with Date index and financial data.
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        """
        if asset_class not in self.asset_classes:
            raise ValueError(f"Invalid asset class. Choose from {self.asset_classes}")

        # Ensure Date index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # Normalize columns
        df = self._normalize_columns(df)

        # Write to HDF5 (raw storage)
        hdf_path = os.path.join(self.raw_paths[asset_class], f"{ticker}.h5")
        df.to_hdf(hdf_path, key=ticker, mode='w', complevel=9, complib='blosc')

        # Write single Parquet file
        parquet_path = os.path.join(self.processed_paths[asset_class], f"{ticker}.parquet")
        table = pa.Table.from_pandas(df)
        pq.write_table(table, parquet_path, compression='snappy')

        # Update Polars cache, ensuring 'Date' column
        cache_key = f"{asset_class}/{ticker}"
        df_pl = pl.from_pandas(df.reset_index())
        # Check if the index column needs renaming to 'Date'
        index_columns = [col for col in df_pl.columns if col in ['index', '__index_level_0__', 'Date']]
        if index_columns and index_columns[0] != 'Date':
            df_pl = df_pl.rename({index_columns[0]: 'Date'})
        # Cast Date to datetime[μs, UTC] for consistency
        df_pl = df_pl.with_columns(pl.col("Date").cast(pl.Datetime("us", "UTC")))
        self.cache[cache_key] = df_pl

    def query(self, ticker, start, end, asset_class="equities"):
        """
        Query data for a ticker within a date range.
        Args:
            ticker (str): Asset ticker (e.g., 'SPY', 'EURUSD=X', 'BTC-USD').
            start (str): Start date in 'YYYY-MM-DD'.
            end (str): End date in 'YYYY-MM-DD'.
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        Returns:
            pandas.DataFrame: Filtered data with Date index.
        """
        if asset_class not in self.asset_classes:
            raise ValueError(f"Invalid asset class. Choose from {self.asset_classes}")

        start_dt = pd.to_datetime(start).tz_localize('UTC')
        end_dt = pd.to_datetime(end).tz_localize('UTC')
        cache_key = f"{asset_class}/{ticker}"

        # Check Polars cache
        if cache_key in self.cache:
            df_pl = self.cache[cache_key]
            # Ensure 'Date' column exists
            index_columns = [col for col in df_pl.columns if col in ['index', '__index_level_0__', 'Date']]
            if index_columns and index_columns[0] != 'Date':
                df_pl = df_pl.rename({index_columns[0]: 'Date'})
            # Cast Date to datetime[μs, UTC] for consistency
            df_pl = df_pl.with_columns(pl.col("Date").cast(pl.Datetime("us", "UTC")))
            df_pl = df_pl.filter(
                (pl.col("Date") >= start_dt) & (pl.col("Date") <= end_dt)
            )
            if not df_pl.is_empty():
                return df_pl.to_pandas().set_index("Date")

        # Check single Parquet
        parquet_path = os.path.join(self.processed_paths[asset_class], f"{ticker}.parquet")
        if os.path.exists(parquet_path):
            df_pl = pl.read_parquet(parquet_path)
            # Normalize columns in Parquet if needed
            if isinstance(df_pl.columns, list) and any(col.startswith("('") for col in df_pl.columns):
                df_pl = df_pl.rename({col: col.split("'")[1] for col in df_pl.columns if col.startswith("('")})
            # Ensure 'Date' column
            index_columns = [col for col in df_pl.columns if col in ['index', '__index_level_0__', 'Date']]
            if index_columns and index_columns[0] != 'Date':
                df_pl = df_pl.rename({index_columns[0]: 'Date'})
            # Cast Date to datetime[μs, UTC]
            df_pl = df_pl.with_columns(pl.col("Date").cast(pl.Datetime("us", "UTC")))
            df_pl = df_pl.filter(
                (pl.col("Date") >= start_dt) & (pl.col("Date") <= end_dt)
            )
            if not df_pl.is_empty():
                self.cache[cache_key] = df_pl
                return df_pl.to_pandas().set_index("Date")

        # Fall back to HDF5
        hdf_path = os.path.join(self.raw_paths[asset_class], f"{ticker}.h5")
        if os.path.exists(hdf_path):
            df = pd.read_hdf(hdf_path, key=ticker)
            df = self._normalize_columns(df)  # Normalize columns
            df = df.loc[start_dt:end_dt]
            if not df.empty:
                self.write(ticker, df, asset_class)  # Update Parquet and cache
                return df

        raise ValueError(f"No data found for {ticker} in {asset_class}")

# Example usage with yfinance
if __name__ == "__main__":
    import yfinance as yf
    
    # Fetch data for different asset classes
    tickers = {
        "equities": "SPY",
        "fx": "EURUSD=X",
        "crypto": "BTC-USD",
        "commodities": "GC=F"
    }
    start_date = "2020-01-01"
    end_date = "2021-12-31"
    
    # Initialize DataStore
    store = DataStore()
    
    # Write data
    for asset_class, ticker in tickers.items():
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        store.write(ticker, df, asset_class)
        print(f"Stored {ticker} ({asset_class})")
    
    # Query data
    for asset_class, ticker in tickers.items():
        result = store.query(ticker, start="2020-01-01", end="2020-12-31", asset_class=asset_class)
        print(f"\nQueried {ticker} ({asset_class}) Data (2020):")
        print(result.head())