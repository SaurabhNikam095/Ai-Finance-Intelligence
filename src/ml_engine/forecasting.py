import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings

warnings.filterwarnings('ignore')

class FinancialForecaster:
    def __init__(self, forecast_periods=30):
        """
        Initializes the forecaster.
        forecast_periods: Number of future days to predict.
        """
        self.forecast_periods = forecast_periods
        
    def forecast_balance(self, df):
        """
        Forecasts the 'Balance' column into the future.
        Returns a DataFrame containing future dates and predicted balances.
        """
        if df.empty or 'Balance' not in df.columns or 'Date' not in df.columns:
            return pd.DataFrame()
        
        # Ensure daily frequency by aggregating and filling missing dates
        df['Date'] = pd.to_datetime(df['Date']).dt.date
        daily_balance = df.groupby('Date')['Balance'].last().reset_index()
        daily_balance.set_index('Date', inplace=True)
        daily_balance.index = pd.to_datetime(daily_balance.index)
        
        # Re-index to ensure there are no missing dates, front-fill balance
        idx = pd.date_range(daily_balance.index.min(), daily_balance.index.max())
        daily_balance = daily_balance.reindex(idx, method='ffill')
        
        # Fit Holt-Winters model (deals well with trend and some seasonality)
        # Using additive since balance growth is roughly linear/additive
        try:
             model = ExponentialSmoothing(daily_balance['Balance'], trend='add', seasonal=None, initialization_method="estimated")
             fit_model = model.fit()
             
             # Forecast
             forecast = fit_model.forecast(self.forecast_periods)
             
             forecast_df = pd.DataFrame({
                 'Date': forecast.index,
                 'Predicted_Balance': forecast.values
             })
             return forecast_df
             
        except Exception as e:
             print(f"Forecasting error: {e}")
             return pd.DataFrame()

if __name__ == "__main__":
    import os
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "synthetic_transactions.csv")
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        forecaster = FinancialForecaster(forecast_periods=14)
        forecast_df = forecaster.forecast_balance(df)
        print("14-Day Balance Forecast:")
        print(forecast_df.head(5))
    else:
        print("Data file not found. Run data_generator.py first.")
