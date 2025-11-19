import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import joblib
import os


def download_stock_data(symbol, period='1y'):
    """Download stock data using yfinance"""
    stock = yf.Ticker(symbol)
    df = stock.history(period=period)
    return df


def create_features(df):
    """Create features for the model"""
    df = df.copy()

    # Basic price features
    df['returns'] = df['Close'].pct_change()
    df['volatility'] = df['returns'].rolling(window=5).std()

    # Moving averages
    df['ma5'] = df['Close'].rolling(window=5).mean()
    df['ma20'] = df['Close'].rolling(window=20).mean()

    # Drop NaN values
    df = df.dropna()

    # Create target (next day's close price)
    df['target'] = df['Close'].shift(-1)
    df = df.dropna()

    return df


def train_model(symbol='RELIANCE.NS', save_path='models'):
    """Train and save the stock prediction model"""
    # Create models directory if it doesn't exist
    os.makedirs(save_path, exist_ok=True)

    # Download and prepare data
    print(f"Downloading data for {symbol}...")
    df = download_stock_data(symbol)
    df = create_features(df)

    if df.empty:
        raise ValueError(f"No data found for symbol: {symbol}")

    # Prepare features and target
    X = df[['returns', 'volatility', 'ma5', 'ma20']]
    y = df['target']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )

    # Create and train model pipeline
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    print("Training model...")
    model.fit(X_train, y_train)

    # Save the model
    model_path = os.path.join(save_path, f'{symbol.replace(".", "_")}_model.joblib')
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

    # Evaluate model
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Training R²: {train_score:.4f}")
    print(f"Test R²: {test_score:.4f}")

    return model, X_test, y_test


if __name__ == "__main__":
    # Example usage
    symbol = 'RELIANCE.NS'  # Example stock symbol (NSE: Reliance Industries)
    model, X_test, y_test = train_model(symbol=symbol)
