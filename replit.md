# Overview

AI Trading Bot is a comprehensive machine learning-powered trading system specifically designed for Indian stock market indices (NIFTY and BANKNIFTY). The application combines real-time model training capabilities with an interactive dashboard for monitoring and controlling trading operations. The system supports multiple ML models (RandomForest, Gradient Boosting, Neural Networks), multi-timeframe analysis (15m, 30m, 1h), and provides advanced features like automatic retraining, model versioning, and Telegram alerts for trade notifications.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Application Structure
The system follows a modular architecture with clear separation of concerns:

- **Dual-Server Architecture**: Runs both FastAPI backend (port 8000) and Dash dashboard (port 5000) in parallel threads
- **Microservices Pattern**: Core functionality is split into dedicated modules for training, data processing, ML models, strategies, and notifications
- **Event-Driven Training**: Background training processes with real-time status updates and performance monitoring

## Frontend Architecture
- **Interactive Dashboard**: Built with Dash/Plotly for real-time monitoring and control
- **Real-time Updates**: Live performance metrics, training progress, and trade analysis visualization
- **Responsive Design**: Control panels for training configuration, model selection, and strategy management

## Backend Architecture
- **FastAPI REST API**: Provides endpoints for training control, model management, and system status
- **Asynchronous Processing**: Background tasks for model training and data processing
- **CORS Enabled**: Supports cross-origin requests between dashboard and API

## Data Processing Pipeline
- **Yahoo Finance Integration**: Primary data source for OHLCV market data
- **Technical Indicators**: 20+ built-in technical analysis tools for feature engineering
- **Data Filtering**: Comprehensive preprocessing with outlier detection and data validation
- **Multi-timeframe Support**: Handles 15m, 30m, 1h, and daily intervals

## Machine Learning Framework
- **Multi-Model Support**: RandomForest, Gradient Boosting, and Neural Networks (TensorFlow/Keras)
- **Fallback Architecture**: Graceful degradation to scikit-learn if TensorFlow unavailable
- **Model Versioning**: Automatic backup and rollback capabilities with performance tracking
- **Cross-validation**: Built-in model evaluation and performance metrics

## Strategy System
- **Pluggable Architecture**: Abstract base class for implementing custom trading strategies
- **Signal Generation**: Automated buy/sell signal creation based on technical indicators
- **Performance Analytics**: Sharpe ratio, win rate, drawdown analysis, and trade detection metrics

## Training and Retraining System
- **Scheduled Retraining**: Configurable automatic model updates (daily/weekly/monthly)
- **Performance-Based Triggers**: Automatic retraining when model performance degrades
- **Thread-Safe Operations**: Concurrent training management with status synchronization

# External Dependencies

## Core Dependencies
- **FastAPI & Uvicorn**: Web framework and ASGI server for REST API
- **Dash & Plotly**: Interactive dashboard framework and visualization library
- **Pandas & NumPy**: Data manipulation and numerical computing
- **Scikit-learn**: Machine learning models and preprocessing tools
- **TensorFlow/Keras**: Deep learning framework (optional, with fallback)

## Data Sources
- **Yahoo Finance (yfinance)**: Primary market data provider for Indian indices
- **Alpha Vantage**: Secondary data source (configurable, currently disabled)
- **Polygon API**: Alternative data provider (configurable, currently disabled)

## Notification Services
- **Telegram Bot API**: Real-time trade alerts and system notifications
- **Environment-based Configuration**: Bot token and chat ID via environment variables

## Development Tools
- **Schedule**: Task scheduling for automatic retraining
- **Joblib**: Model serialization and persistence
- **Requests**: HTTP client for external API communications
- **Python-multipart**: File upload support for API endpoints

## Infrastructure
- **Threading**: Concurrent execution of API server and dashboard
- **Logging**: Comprehensive logging system with file and console output
- **Configuration Management**: Environment-based settings with fallback defaults
- **File System**: Local storage for models, logs, and configuration files