import matplotlib
# Set non-interactive backend to avoid Tkinter issues
matplotlib.use('Agg')
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta
from data_fetcher import DataFetcher

class DataVisualizer:
    def __init__(self, fetcher=None, plot_dir="./plots"):
        """
        Initialize DataVisualizer with DataFetcher.
        Args:
            fetcher (DataFetcher): Instance for fetching data.
            plot_dir (str): Directory to save plots.
        """
        self.fetcher = fetcher or DataFetcher()
        self.plot_dir = plot_dir
        os.makedirs(self.plot_dir, exist_ok=True)
        self.valid_asset_classes = ["equities", "fx", "crypto", "commodities", "economic"]

    def visualize(self, ticker, asset_class="equities"):
        """
        Visualize raw data for a ticker using DataFetcher.
        Args:
            ticker (str): Asset ticker (e.g., 'SPY').
            asset_class (str): Asset class ('equities', 'fx', 'crypto', 'commodities', 'economic').
        Returns:
            str: Path to saved plot file.
        """
        # Validate inputs
        if asset_class not in self.valid_asset_classes:
            raise ValueError(f"Invalid asset class. Choose from {self.valid_asset_classes}")

        # Fetch data
        try:
            df = self.fetcher.get(ticker, asset_class=asset_class, use_earliest_if_unavailable=True)
        except ValueError as e:
            raise ValueError(f"Failed to fetch data for {ticker} ({asset_class}): {e}")

        if df is None or df.empty:
            raise ValueError(f"No data available for {ticker} in {asset_class}")

        # Ensure Date index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # Print the first few rows of the data for inspection
        print(f"\nRaw data for {ticker} ({asset_class}):")
        print(df.head())

        # Set up plot
        plt.figure(figsize=(15, 10))

        # Plot price series (Close for non-economic, ticker column for economic)
        if asset_class != "economic":
            if 'Close' not in df.columns:
                raise ValueError(f"'Close' column not found for {ticker} in {asset_class}")
            plt.plot(df.index, df['Close'], label=f'{ticker} Close', color='blue', alpha=0.5)
            if 'Adj Close' in df.columns:
                plt.plot(df.index, df['Adj Close'], label=f'{ticker} Adj Close', color='cyan', linestyle='--')
        else:
            if ticker not in df.columns:
                raise ValueError(f"Column '{ticker}' not found for {ticker} in economic data")
            plt.plot(df.index, df[ticker], label=f'{ticker}', color='blue', alpha=0.5)

        # Indicate last trading day
        today = datetime(2025, 10, 25)  # Current date: Saturday, October 25, 2025
        last_trading_day = today - timedelta(days=1)  # Friday, October 24, 2025
        last_trading_day = pd.Timestamp(last_trading_day).tz_localize('UTC')
        plt.axvline(x=last_trading_day, color='green', linestyle='--', label=f'Last Trading Day ({last_trading_day.date()})')

        # Plot formatting
        plt.title(f'Raw Data Visualization for {ticker} ({asset_class})')
        plt.xlabel('Date')
        plt.ylabel('Price' if asset_class != 'economic' else 'Value')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(self.plot_dir, f"{ticker}_{asset_class}.png")
        plt.savefig(plot_path)
        plt.close()

        return plot_path

# Example usage
if __name__ == "__main__":
    fetcher = DataFetcher(fred_api_key='YOUR_FRED_API_KEY')  # Replace with actual key
    visualizer = DataVisualizer(fetcher=fetcher)

    # Visualize data for SPY
    try:
        plot_path = visualizer.visualize('SPY', asset_class="equities")
        print(f"Plot saved to: {plot_path}")
    except ValueError as e:
        print(f"Error: {e}")

    # Visualize for a sample of other tickers
    sample_tickers = [
        'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META',  # Tech
        'JPM', 'BAC', 'WFC', 'C', 'GS',          # Financials
        'JNJ', 'PFE', 'MRK', 'ABBV', 'BMY',      # Healthcare
        'XOM', 'CVX', 'COP', 'SLB', 'OXY',       # Energy
        'WMT', 'PG', 'KO', 'PEP', 'COST',        # Consumer Staples
        'NKE', 'MCD', 'SBUX', 'TGT', 'HD',       # Consumer Discretionary
        'BA', 'LMT', 'RTX', 'CAT', 'DE',         # Industrials
        'T', 'VZ', 'CMCSA', 'DIS', 'NFLX',       # Communication Services
        'UNP', 'UPS', 'FDX', 'CSX', 'NSC',       # Transportation
        'MMM', 'GE', 'HON', 'DOW', 'DD'          # Materials/Industrials
    ]

    for ticker in sample_tickers:
        try:
            plot_path = visualizer.visualize(ticker, asset_class="equities")
            print(f"Plot saved to: {plot_path}")
        except ValueError as e:
            print(f"Error: {e}")