import pandas as pd
from sklearn.ensemble import IsolationForest
import numpy as np

class AnomalyDetector:
    def __init__(self, contamination=0.01):
        """
        Initializes the Anomaly Detector using Isolation Forest.
        Contamination is the expected proportion of outliers (1%).
        """
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.is_trained = False
        
    def fit_predict(self, df):
        """
        Fits the model on transaction amounts and predicts anomalies.
        Returns the original DataFrame with new columns: 'Is_Anomaly' and 'Anomaly_Score'.
        """
        if df.empty or 'Amount' not in df.columns:
             return df
        
        # We look for anomalies in the absolute amount (large expenses or large incomes)
        X = np.abs(df[['Amount']].values)
        
        # Fit and predict (-1 for anomaly, 1 for normal)
        predictions = self.model.fit_predict(X)
        
        # Anomaly scores (lower is more abnormal)
        scores = self.model.decision_function(X)
        
        df['Is_Anomaly'] = predictions == -1
        df['Anomaly_Score'] = scores
        
        self.is_trained = True
        return df

if __name__ == "__main__":
    import os
    # Test the model if data exists
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "synthetic_transactions.csv")
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        detector = AnomalyDetector(contamination=0.02)
        df_anomalies = detector.fit_predict(df)
        
        anomalies = df_anomalies[df_anomalies['Is_Anomaly'] == True]
        print(f"Found {len(anomalies)} anomalies.")
        print(anomalies[['Date', 'Description', 'Amount', 'Anomaly_Score']])
    else:
        print("Data file not found. Run data_generator.py first.")
