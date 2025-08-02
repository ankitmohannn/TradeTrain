"""
Utility Functions
Common utilities and helper functions for the trading bot
"""

import logging
import json
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from pathlib import Path
import threading

# Global training status
_training_status = {
    'is_training': False,
    'current_epoch': 0,
    'total_epochs': 0,
    'current_model': None,
    'last_update': None,
    'loss_history': [],
    'accuracy_history': []
}

_status_lock = threading.Lock()

def setup_logging(log_level: str = "INFO", log_file: str = "logs/trading_bot.log"):
    """
    Setup logging configuration
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file
    """
    # Create logs directory if it doesn't exist
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    # Set specific loggers
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('tensorflow').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)

def get_training_status() -> Dict:
    """Get current training status"""
    with _status_lock:
        return _training_status.copy()

def update_training_status(updates: Dict):
    """Update training status"""
    with _status_lock:
        _training_status.update(updates)
        _training_status['last_update'] = datetime.now().isoformat()

def save_config(config: Dict, filepath: str = "config/bot_config.json"):
    """
    Save configuration to file
    
    Args:
        config: Configuration dictionary
        filepath: Path to save config file
    """
    try:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=4, default=str)
        logging.info(f"Configuration saved to {filepath}")
    except Exception as e:
        logging.error(f"Error saving configuration: {e}")

def load_config(filepath: str = "config/bot_config.json") -> Dict:
    """
    Load configuration from file
    
    Args:
        filepath: Path to config file
    
    Returns:
        Configuration dictionary
    """
    try:
        if Path(filepath).exists():
            with open(filepath, 'r') as f:
                config = json.load(f)
            logging.info(f"Configuration loaded from {filepath}")
            return config
        else:
            logging.warning(f"Config file {filepath} not found, using defaults")
            return {}
    except Exception as e:
        logging.error(f"Error loading configuration: {e}")
        return {}

def validate_data(data: pd.DataFrame, required_columns: List[str]) -> bool:
    """
    Validate that DataFrame contains required columns and data
    
    Args:
        data: DataFrame to validate
        required_columns: List of required column names
    
    Returns:
        True if valid, False otherwise
    """
    try:
        if data.empty:
            logging.error("DataFrame is empty")
            return False
        
        missing_columns = set(required_columns) - set(data.columns)
        if missing_columns:
            logging.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for null values in required columns
        null_counts = data[required_columns].isnull().sum()
        if null_counts.any():
            logging.warning(f"Null values found in columns: {null_counts[null_counts > 0].to_dict()}")
        
        return True
        
    except Exception as e:
        logging.error(f"Error validating data: {e}")
        return False

def calculate_returns(prices: pd.Series, method: str = "simple") -> pd.Series:
    """
    Calculate returns from price series
    
    Args:
        prices: Series of prices
        method: 'simple' or 'log' returns
    
    Returns:
        Series of returns
    """
    try:
        if method == "log":
            returns = np.log(prices / prices.shift(1))
        else:
            returns = prices.pct_change()
        
        return returns.fillna(0)
        
    except Exception as e:
        logging.error(f"Error calculating returns: {e}")
        return pd.Series()

def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """
    Calculate Sharpe ratio
    
    Args:
        returns: Series of returns
        risk_free_rate: Annual risk-free rate
    
    Returns:
        Sharpe ratio
    """
    try:
        if returns.empty or returns.std() == 0:
            return 0.0
        
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        sharpe = excess_returns.mean() / returns.std() * np.sqrt(252)
        
        return float(sharpe)
        
    except Exception as e:
        logging.error(f"Error calculating Sharpe ratio: {e}")
        return 0.0

def calculate_max_drawdown(returns: pd.Series) -> float:
    """
    Calculate maximum drawdown
    
    Args:
        returns: Series of returns
    
    Returns:
        Maximum drawdown as a negative percentage
    """
    try:
        if returns.empty:
            return 0.0
        
        cumulative_returns = (1 + returns).cumprod()
        rolling_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        return float(max_drawdown)
        
    except Exception as e:
        logging.error(f"Error calculating max drawdown: {e}")
        return 0.0

def calculate_volatility(returns: pd.Series, annualize: bool = True) -> float:
    """
    Calculate volatility (standard deviation of returns)
    
    Args:
        returns: Series of returns
        annualize: Whether to annualize the volatility
    
    Returns:
        Volatility
    """
    try:
        if returns.empty:
            return 0.0
        
        vol = returns.std()
        if annualize:
            vol *= np.sqrt(252)  # Annualize assuming 252 trading days
        
        return float(vol)
        
    except Exception as e:
        logging.error(f"Error calculating volatility: {e}")
        return 0.0

def calculate_win_rate(returns: pd.Series) -> float:
    """
    Calculate win rate (percentage of positive returns)
    
    Args:
        returns: Series of returns
    
    Returns:
        Win rate as a percentage
    """
    try:
        if returns.empty:
            return 0.0
        
        positive_returns = returns[returns > 0]
        non_zero_returns = returns[returns != 0]
        
        if len(non_zero_returns) == 0:
            return 0.0
        
        win_rate = len(positive_returns) / len(non_zero_returns)
        return float(win_rate)
        
    except Exception as e:
        logging.error(f"Error calculating win rate: {e}")
        return 0.0

def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format a decimal value as a percentage string
    
    Args:
        value: Decimal value (e.g., 0.1234)
        decimals: Number of decimal places
    
    Returns:
        Formatted percentage string
    """
    try:
        return f"{value * 100:.{decimals}f}%"
    except:
        return "0.00%"

def format_currency(value: float, currency: str = "$", decimals: int = 2) -> str:
    """
    Format a value as currency
    
    Args:
        value: Numeric value
        currency: Currency symbol
        decimals: Number of decimal places
    
    Returns:
        Formatted currency string
    """
    try:
        return f"{currency}{value:,.{decimals}f}"
    except:
        return f"{currency}0.00"

def get_market_hours(timezone: str = "US/Eastern") -> Dict[str, str]:
    """
    Get market hours for different exchanges
    
    Args:
        timezone: Timezone for market hours
    
    Returns:
        Dictionary with market hours
    """
    market_hours = {
        "NYSE": {"open": "09:30", "close": "16:00"},
        "NASDAQ": {"open": "09:30", "close": "16:00"},
        "NSE": {"open": "09:15", "close": "15:30"},
        "LSE": {"open": "08:00", "close": "16:30"}
    }
    return market_hours

def is_market_open(exchange: str = "NYSE", current_time: Optional[datetime] = None) -> bool:
    """
    Check if market is currently open
    
    Args:
        exchange: Exchange name
        current_time: Current time (defaults to now)
    
    Returns:
        True if market is open
    """
    try:
        if current_time is None:
            current_time = datetime.now()
        
        market_hours = get_market_hours()
        if exchange not in market_hours:
            return False
        
        # For simplicity, assume market is open on weekdays during market hours
        if current_time.weekday() >= 5:  # Weekend
            return False
        
        open_time = datetime.strptime(market_hours[exchange]["open"], "%H:%M").time()
        close_time = datetime.strptime(market_hours[exchange]["close"], "%H:%M").time()
        current_time_only = current_time.time()
        
        return open_time <= current_time_only <= close_time
        
    except Exception as e:
        logging.error(f"Error checking market hours: {e}")
        return False

def clean_data_for_json(data: Any) -> Any:
    """
    Clean data to make it JSON serializable
    
    Args:
        data: Data to clean
    
    Returns:
        JSON-serializable data
    """
    if isinstance(data, pd.DataFrame):
        return data.to_dict('records')
    elif isinstance(data, pd.Series):
        return data.to_list()
    elif isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, (np.integer, np.floating)):
        return float(data)
    elif isinstance(data, np.bool_):
        return bool(data)
    elif isinstance(data, datetime):
        return data.isoformat()
    elif isinstance(data, dict):
        return {k: clean_data_for_json(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [clean_data_for_json(item) for item in data]
    else:
        return data

def create_performance_report(returns: pd.Series, trades: Optional[pd.DataFrame] = None) -> Dict:
    """
    Create a comprehensive performance report
    
    Args:
        returns: Series of returns
        trades: DataFrame of trades (optional)
    
    Returns:
        Performance report dictionary
    """
    try:
        if returns.empty:
            return {}
        
        total_return = (1 + returns).prod() - 1
        sharpe_ratio = calculate_sharpe_ratio(returns)
        max_drawdown = calculate_max_drawdown(returns)
        volatility = calculate_volatility(returns)
        win_rate = calculate_win_rate(returns)
        
        report = {
            'total_return': total_return,
            'annualized_return': (1 + total_return) ** (252 / len(returns)) - 1,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'volatility': volatility,
            'win_rate': win_rate,
            'total_trades': len(returns[returns != 0]),
            'profitable_trades': len(returns[returns > 0]),
            'losing_trades': len(returns[returns < 0]),
            'average_return': returns.mean(),
            'best_trade': returns.max(),
            'worst_trade': returns.min()
        }
        
        if trades is not None and not trades.empty:
            report.update({
                'total_trades_count': len(trades),
                'average_trade_duration': trades.get('duration', pd.Series()).mean() if 'duration' in trades.columns else 0
            })
        
        return report
        
    except Exception as e:
        logging.error(f"Error creating performance report: {e}")
        return {}

def retry_on_failure(max_retries: int = 3, delay: float = 1.0):
    """
    Decorator to retry function on failure
    
    Args:
        max_retries: Maximum number of retries
        delay: Delay between retries in seconds
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        logging.error(f"Function {func.__name__} failed after {max_retries} attempts: {e}")
                        raise
                    else:
                        logging.warning(f"Function {func.__name__} failed (attempt {attempt + 1}): {e}")
                        time.sleep(delay)
            return None
        return wrapper
    return decorator

# Environment variable helpers
def get_env_var(var_name: str, default_value: Any = None, required: bool = False) -> Any:
    """
    Get environment variable with optional default and validation
    
    Args:
        var_name: Environment variable name
        default_value: Default value if not found
        required: Whether the variable is required
    
    Returns:
        Environment variable value
    """
    value = os.getenv(var_name, default_value)
    
    if required and value is None:
        raise ValueError(f"Required environment variable {var_name} not found")
    
    return value

# Data validation helpers
def validate_numeric_range(value: float, min_val: float, max_val: float, name: str = "Value") -> bool:
    """
    Validate that a numeric value is within a specified range
    
    Args:
        value: Value to validate
        min_val: Minimum allowed value
        max_val: Maximum allowed value
        name: Name for error messages
    
    Returns:
        True if valid
    """
    if not isinstance(value, (int, float)):
        logging.error(f"{name} must be numeric")
        return False
    
    if value < min_val or value > max_val:
        logging.error(f"{name} must be between {min_val} and {max_val}")
        return False
    
    return True
