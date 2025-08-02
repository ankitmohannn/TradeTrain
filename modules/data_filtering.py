"""
Data Filtering Module
Handles data preprocessing, cleaning, and feature engineering for trading data
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import yfinance as yf

logger = logging.getLogger(__name__)

class DataFilter:
    """Data filtering and preprocessing class"""
    
    def __init__(self):
        self.required_columns = ['open', 'high', 'low', 'close', 'volume']
        self.technical_indicators = {}
    
    def fetch_data(self, symbol: str, timeframe: str, period: str = "1y") -> pd.DataFrame:
        """
        Fetch historical data for given symbol and timeframe
        
        Args:
            symbol: Trading symbol (e.g., 'NIFTY', 'BANKNIFTY')
            timeframe: Time interval ('15m', '30m', '1h', '1d')
            period: Data period ('1y', '2y', '5y', 'max')
        
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Map symbols to Yahoo Finance tickers
            symbol_map = {
                'NIFTY': '^NSEI',
                'BANKNIFTY': '^NSEBANK',
                'NIFTY50': '^NSEI',
                'BANKNIFTY': '^NSEBANK'
            }
            
            ticker = symbol_map.get(symbol.upper(), symbol)
            logger.info(f"Fetching data for {ticker} with timeframe {timeframe}")
            
            # Fetch data using yfinance
            stock = yf.Ticker(ticker)
            data = stock.history(period=period, interval=timeframe)
            
            if data.empty:
                logger.warning(f"No data found for {symbol}")
                return pd.DataFrame()
            
            # Standardize column names
            data.columns = [col.lower() for col in data.columns]
            
            # Ensure required columns exist
            missing_cols = set(self.required_columns) - set(data.columns)
            if missing_cols:
                logger.error(f"Missing required columns: {missing_cols}")
                return pd.DataFrame()
            
            # Reset index to make datetime a column
            data.reset_index(inplace=True)
            data.rename(columns={'date': 'datetime'}, inplace=True)
            
            logger.info(f"Successfully fetched {len(data)} rows of data")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return pd.DataFrame()
    
    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess the data
        
        Args:
            data: Raw OHLCV DataFrame
        
        Returns:
            Cleaned DataFrame
        """
        try:
            if data.empty:
                return data
            
            # Remove duplicates
            data = data.drop_duplicates()
            
            # Handle missing values
            data = data.dropna(subset=self.required_columns)
            
            # Ensure positive values for price and volume
            for col in ['open', 'high', 'low', 'close']:
                data = data[data[col] > 0]
            
            data = data[data['volume'] >= 0]
            
            # Sort by datetime
            if 'datetime' in data.columns:
                data = data.sort_values('datetime').reset_index(drop=True)
            
            # Validate OHLC relationships
            valid_ohlc = (
                (data['high'] >= data['open']) &
                (data['high'] >= data['close']) &
                (data['low'] <= data['open']) &
                (data['low'] <= data['close']) &
                (data['high'] >= data['low'])
            )
            
            data = data[valid_ohlc].reset_index(drop=True)
            
            logger.info(f"Data cleaned: {len(data)} valid rows remaining")
            return data
            
        except Exception as e:
            logger.error(f"Error cleaning data: {e}")
            return pd.DataFrame()
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to the dataset
        
        Args:
            data: OHLCV DataFrame
        
        Returns:
            DataFrame with technical indicators
        """
        try:
            if data.empty:
                return data
            
            df = data.copy()
            
            # Simple Moving Averages
            df['sma_5'] = df['close'].rolling(window=5).mean()
            df['sma_10'] = df['close'].rolling(window=10).mean()
            df['sma_20'] = df['close'].rolling(window=20).mean()
            df['sma_50'] = df['close'].rolling(window=50).mean()
            
            # Exponential Moving Averages
            df['ema_12'] = df['close'].ewm(span=12).mean()
            df['ema_26'] = df['close'].ewm(span=26).mean()
            
            # MACD
            df['macd'] = df['ema_12'] - df['ema_26']
            df['macd_signal'] = df['macd'].ewm(span=9).mean()
            df['macd_histogram'] = df['macd'] - df['macd_signal']
            
            # RSI
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            df['bb_middle'] = df['close'].rolling(window=20).mean()
            bb_std = df['close'].rolling(window=20).std()
            df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
            df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
            df['bb_width'] = df['bb_upper'] - df['bb_lower']
            df['bb_position'] = (df['close'] - df['bb_lower']) / df['bb_width']
            
            # Volume indicators
            df['volume_sma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            # Price change indicators
            df['price_change'] = df['close'].pct_change()
            df['high_low_ratio'] = (df['high'] - df['low']) / df['close']
            df['open_close_ratio'] = (df['close'] - df['open']) / df['open']
            
            # Volatility
            df['volatility'] = df['price_change'].rolling(window=20).std()
            
            # Support and Resistance levels
            df['support'] = df['low'].rolling(window=20).min()
            df['resistance'] = df['high'].rolling(window=20).max()
            
            logger.info("Technical indicators added successfully")
            return df
            
        except Exception as e:
            logger.error(f"Error adding technical indicators: {e}")
            return data
    
    def create_features(self, data: pd.DataFrame, lookback_period: int = 10) -> pd.DataFrame:
        """
        Create feature matrix for machine learning
        
        Args:
            data: DataFrame with technical indicators
            lookback_period: Number of periods to look back for features
        
        Returns:
            DataFrame with features
        """
        try:
            if data.empty:
                return data
            
            df = data.copy()
            
            # Create lagged features
            feature_columns = [
                'close', 'volume', 'rsi', 'macd', 'bb_position',
                'volume_ratio', 'volatility', 'price_change'
            ]
            
            for col in feature_columns:
                if col in df.columns:
                    for lag in range(1, lookback_period + 1):
                        df[f'{col}_lag_{lag}'] = df[col].shift(lag)
            
            # Create rolling statistics
            for col in ['close', 'volume']:
                if col in df.columns:
                    df[f'{col}_rolling_mean'] = df[col].rolling(window=5).mean()
                    df[f'{col}_rolling_std'] = df[col].rolling(window=5).std()
                    df[f'{col}_rolling_min'] = df[col].rolling(window=5).min()
                    df[f'{col}_rolling_max'] = df[col].rolling(window=5).max()
            
            # Time-based features
            if 'datetime' in df.columns:
                df['hour'] = pd.to_datetime(df['datetime']).dt.hour
                df['day_of_week'] = pd.to_datetime(df['datetime']).dt.dayofweek
                df['month'] = pd.to_datetime(df['datetime']).dt.month
            
            logger.info(f"Features created: {len(df.columns)} total columns")
            return df
            
        except Exception as e:
            logger.error(f"Error creating features: {e}")
            return data
    
    def create_labels(self, data: pd.DataFrame, prediction_horizon: int = 1, 
                     threshold: float = 0.01) -> pd.DataFrame:
        """
        Create labels for supervised learning
        
        Args:
            data: DataFrame with features
            prediction_horizon: Number of periods ahead to predict
            threshold: Minimum price change to consider as signal
        
        Returns:
            DataFrame with labels
        """
        try:
            if data.empty:
                return data
            
            df = data.copy()
            
            # Calculate future returns
            future_price = df['close'].shift(-prediction_horizon)
            df['future_return'] = (future_price - df['close']) / df['close']
            
            # Create binary labels
            df['signal'] = 0  # 0: Hold, 1: Buy, -1: Sell
            df.loc[df['future_return'] > threshold, 'signal'] = 1  # Buy signal
            df.loc[df['future_return'] < -threshold, 'signal'] = -1  # Sell signal
            
            # Create classification labels (for multi-class)
            df['direction'] = 0  # 0: Hold, 1: Up, 2: Down
            df.loc[df['future_return'] > threshold, 'direction'] = 1
            df.loc[df['future_return'] < -threshold, 'direction'] = 2
            
            # Remove rows without future data
            df = df.dropna(subset=['future_return']).reset_index(drop=True)
            
            logger.info(f"Labels created: {len(df)} samples")
            return df
            
        except Exception as e:
            logger.error(f"Error creating labels: {e}")
            return data
    
    def split_data(self, data: pd.DataFrame, train_ratio: float = 0.7, 
                  val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets
        
        Args:
            data: Complete dataset
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
        
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        try:
            if data.empty:
                return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            
            n = len(data)
            train_end = int(n * train_ratio)
            val_end = int(n * (train_ratio + val_ratio))
            
            train_df = data.iloc[:train_end].copy()
            val_df = data.iloc[train_end:val_end].copy()
            test_df = data.iloc[val_end:].copy()
            
            logger.info(f"Data split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
            return train_df, val_df, test_df
            
        except Exception as e:
            logger.error(f"Error splitting data: {e}")
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    
    def get_feature_columns(self, data: pd.DataFrame) -> List[str]:
        """
        Get list of feature columns for ML training
        
        Args:
            data: DataFrame with features
        
        Returns:
            List of feature column names
        """
        exclude_columns = [
            'datetime', 'date', 'open', 'high', 'low', 'close', 'volume',
            'future_return', 'signal', 'direction'
        ]
        
        feature_columns = [col for col in data.columns if col not in exclude_columns]
        return feature_columns
