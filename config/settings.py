"""
Configuration Settings
Central configuration management for the AI Trading Bot
"""

import os
from typing import List, Dict, Any
from pathlib import Path

# Application Settings
APP_NAME = "AI Trading Bot"
APP_VERSION = "1.0.0"
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

# Server Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
DASHBOARD_HOST = os.getenv("DASHBOARD_HOST", "0.0.0.0")
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "5000"))

# CORS Settings
ALLOWED_ORIGINS = [
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    f"http://{DASHBOARD_HOST}:{DASHBOARD_PORT}",
    f"http://localhost:{DASHBOARD_PORT}",
    f"http://127.0.0.1:{DASHBOARD_PORT}"
]

# Database Settings (if needed for future expansion)
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./trading_bot.db")

# Data Sources Configuration
DATA_SOURCES = {
    "yahoo_finance": {
        "enabled": True,
        "timeout": 30,
        "retry_attempts": 3
    },
    "alpha_vantage": {
        "enabled": False,
        "api_key": os.getenv("ALPHA_VANTAGE_API_KEY", ""),
        "timeout": 30
    },
    "polygon": {
        "enabled": False,
        "api_key": os.getenv("POLYGON_API_KEY", ""),
        "timeout": 30
    }
}

# Trading Configuration
TRADING_CONFIG = {
    "symbols": ["NIFTY", "BANKNIFTY"],
    "timeframes": ["15m", "30m", "1h"],
    "default_symbol": "NIFTY",
    "default_timeframe": "15m",
    "max_positions": 5,
    "position_size": 0.1,  # 10% of portfolio per position
    "stop_loss": 0.02,     # 2% stop loss
    "take_profit": 0.04    # 4% take profit
}

# Machine Learning Configuration
ML_CONFIG = {
    "default_model": "RandomForest",
    "training_data_period": "2y",
    "min_training_samples": 1000,
    "test_size": 0.2,
    "validation_size": 0.1,
    "random_state": 42,
    "feature_selection": True,
    "hyperparameter_tuning": False
}

# Model Parameters
MODEL_PARAMS = {
    "RandomForest": {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42
    },
    "GradientBoosting": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "random_state": 42
    },
    "NeuralNetwork": {
        "hidden_layers": [64, 32],
        "dropout_rate": 0.2,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 100,
        "early_stopping_patience": 10
    },
    "LogisticRegression": {
        "C": 1.0,
        "max_iter": 1000,
        "random_state": 42
    },
    "SVM": {
        "C": 1.0,
        "kernel": "rbf",
        "gamma": "scale"
    }
}

# Technical Indicators Configuration
TECHNICAL_INDICATORS = {
    "moving_averages": {
        "periods": [5, 10, 20, 50, 200],
        "types": ["SMA", "EMA"]
    },
    "oscillators": {
        "rsi": {"period": 14, "overbought": 70, "oversold": 30},
        "stochastic": {"k_period": 14, "d_period": 3},
        "macd": {"fast": 12, "slow": 26, "signal": 9}
    },
    "volatility": {
        "bollinger_bands": {"period": 20, "std_dev": 2},
        "atr": {"period": 14}
    },
    "volume": {
        "volume_sma": {"period": 20},
        "volume_ratio": True
    }
}

# Strategy Configuration
STRATEGY_CONFIG = {
    "moving_average_crossover": {
        "fast_period": 10,
        "slow_period": 20,
        "min_volume": 1000000
    },
    "rsi_strategy": {
        "period": 14,
        "oversold": 30,
        "overbought": 70,
        "confirmation_periods": 2
    },
    "macd_strategy": {
        "fast_period": 12,
        "slow_period": 26,
        "signal_period": 9,
        "histogram_threshold": 0
    },
    "bollinger_bands": {
        "period": 20,
        "std_dev": 2,
        "reversion_strategy": True
    }
}

# Risk Management
RISK_MANAGEMENT = {
    "max_daily_loss": 0.05,        # 5% max daily loss
    "max_monthly_loss": 0.15,      # 15% max monthly loss
    "max_drawdown": 0.20,          # 20% max drawdown
    "position_sizing": "fixed",     # fixed, kelly, volatility
    "correlation_limit": 0.7,       # Max correlation between positions
    "var_confidence": 0.95,         # Value at Risk confidence level
    "stress_test_scenarios": 5      # Number of stress test scenarios
}

# Performance Metrics
PERFORMANCE_METRICS = {
    "sharpe_ratio_threshold": 1.0,
    "win_rate_threshold": 0.55,
    "max_drawdown_threshold": 0.15,
    "minimum_trades": 50,
    "reporting_frequency": "daily",
    "benchmark": "^NSEI"  # NIFTY 50 as benchmark
}

# Telegram Configuration
TELEGRAM_CONFIG = {
    "enabled": os.getenv("TELEGRAM_ENABLED", "False").lower() == "true",
    "bot_token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
    "chat_id": os.getenv("TELEGRAM_CHAT_ID", ""),
    "alerts": {
        "trade_signals": True,
        "training_updates": True,
        "performance_alerts": True,
        "system_alerts": True,
        "daily_summary": True
    },
    "alert_thresholds": {
        "performance_drop": 0.1,      # 10% performance drop
        "high_drawdown": 0.1,         # 10% drawdown alert
        "training_failure": True,
        "system_errors": True
    }
}

# Logging Configuration
LOGGING_CONFIG = {
    "level": os.getenv("LOG_LEVEL", "INFO"),
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file_rotation": True,
    "max_file_size": "10MB",
    "backup_count": 5,
    "console_output": True
}

# File Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = DATA_DIR / "models"
HISTORICAL_DATA_DIR = DATA_DIR / "historical"
LOG_DIR = BASE_DIR / "logs"
CONFIG_DIR = BASE_DIR / "config"

# Ensure directories exist
for directory in [DATA_DIR, MODEL_DIR, HISTORICAL_DATA_DIR, LOG_DIR, CONFIG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Training Configuration
TRAINING_CONFIG = {
    "auto_retrain": {
        "enabled": os.getenv("AUTO_RETRAIN", "False").lower() == "true",
        "frequency": "daily",  # daily, weekly, monthly
        "time": "02:00",       # UTC time
        "performance_threshold": 0.7,
        "min_data_points": 1000
    },
    "model_backup": {
        "enabled": True,
        "max_versions": 5,
        "compression": True
    },
    "validation": {
        "cross_validation_folds": 5,
        "time_series_split": True,
        "walk_forward_analysis": True
    }
}

# Dashboard Configuration
DASHBOARD_CONFIG = {
    "refresh_interval": 2000,  # milliseconds
    "chart_themes": {
        "default": "plotly_white",
        "dark": "plotly_dark"
    },
    "max_data_points": 1000,
    "real_time_updates": True,
    "cache_timeout": 300  # seconds
}

# API Configuration
API_CONFIG = {
    "timeout": 30,
    "max_retries": 3,
    "rate_limiting": {
        "enabled": True,
        "requests_per_minute": 60
    },
    "authentication": {
        "enabled": False,
        "api_key": os.getenv("API_KEY", ""),
        "jwt_secret": os.getenv("JWT_SECRET", "your-secret-key")
    }
}

# Market Hours Configuration
MARKET_HOURS = {
    "NSE": {
        "open": "09:15",
        "close": "15:30",
        "timezone": "Asia/Kolkata",
        "trading_days": [0, 1, 2, 3, 4]  # Monday to Friday
    },
    "NYSE": {
        "open": "09:30",
        "close": "16:00",
        "timezone": "US/Eastern",
        "trading_days": [0, 1, 2, 3, 4]
    },
    "LSE": {
        "open": "08:00",
        "close": "16:30",
        "timezone": "Europe/London",
        "trading_days": [0, 1, 2, 3, 4]
    }
}

# Feature Engineering Configuration
FEATURE_ENGINEERING = {
    "lookback_periods": [5, 10, 20, 50],
    "price_features": ["open", "high", "low", "close"],
    "volume_features": ["volume", "volume_ratio"],
    "technical_features": [
        "sma", "ema", "rsi", "macd", "bollinger_bands",
        "stochastic", "atr", "volume_sma"
    ],
    "lag_features": {
        "enabled": True,
        "max_lags": 10,
        "columns": ["close", "volume", "rsi"]
    },
    "rolling_features": {
        "enabled": True,
        "windows": [5, 10, 20],
        "functions": ["mean", "std", "min", "max"]
    },
    "time_features": {
        "enabled": True,
        "include": ["hour", "day_of_week", "month", "quarter"]
    }
}

# Environment-specific overrides
if DEBUG:
    # Development settings
    LOGGING_CONFIG["level"] = "DEBUG"
    API_CONFIG["timeout"] = 60
    TRAINING_CONFIG["auto_retrain"]["enabled"] = False
else:
    # Production settings
    LOGGING_CONFIG["level"] = "INFO"
    API_CONFIG["rate_limiting"]["enabled"] = True

# Validate critical configurations
def validate_config():
    """Validate critical configuration settings"""
    errors = []
    
    # Check required directories
    for directory in [DATA_DIR, MODEL_DIR, LOG_DIR]:
        if not directory.exists():
            errors.append(f"Required directory does not exist: {directory}")
    
    # Check Telegram configuration if enabled
    if TELEGRAM_CONFIG["enabled"]:
        if not TELEGRAM_CONFIG["bot_token"]:
            errors.append("Telegram enabled but bot token not provided")
        if not TELEGRAM_CONFIG["chat_id"]:
            errors.append("Telegram enabled but chat ID not provided")
    
    # Check model parameters
    for model_name, params in MODEL_PARAMS.items():
        if not isinstance(params, dict):
            errors.append(f"Invalid parameters for model {model_name}")
    
    if errors:
        raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")

# Export commonly used settings
__all__ = [
    "API_HOST", "API_PORT", "DASHBOARD_HOST", "DASHBOARD_PORT",
    "TRADING_CONFIG", "ML_CONFIG", "MODEL_PARAMS",
    "TECHNICAL_INDICATORS", "STRATEGY_CONFIG",
    "RISK_MANAGEMENT", "TELEGRAM_CONFIG",
    "DATA_DIR", "MODEL_DIR", "LOG_DIR",
    "validate_config"
]
