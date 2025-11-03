from quality_checker import QualityChecker
from data_visualizer import DataVisualizer
from data_fetcher import DataFetcher
from data_store import DataStore

if __name__ == "__main__":
    fetcher = DataFetcher(fred_api_key='YOUR_FRED_API_KEY')  # Replace with actual key
    store = DataStore()
    visualizer = DataVisualizer(fetcher=fetcher)
    quality_checker = QualityChecker(fetcher=fetcher)  # Single instance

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
            # Check data quality
            report = quality_checker.check(ticker, asset_class="equities")
            print(f"\nQuality Report for {ticker} (equities):")
            print(report)

            # Fix data
            data = quality_checker.fix(ticker, forward_fill=True, adjust_splits=True, asset_class="equities")
            print(f"\nFixed Data for {ticker} (equities) - First 5 Rows:")
            print(data.head())

            # Save fixed data to DataStore
            store.write(ticker, data, asset_class="equities")
            print(f"Saved fixed data for {ticker} to DataStore")

            # Visualize fixed data
            plot_path = visualizer.visualize(ticker, asset_class="equities", df=data)
            print(f"Fixed data plot saved to: {plot_path}")

            # Visualize raw data for comparison
            plot_path = visualizer.visualize(ticker, asset_class="equities")
            print(f"Raw data plot saved to: {plot_path}")

        except ValueError as e:
            print(f"Error processing {ticker} (equities): {e}")