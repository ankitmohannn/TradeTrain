# AI Trading Bot with Integrated Training Dashboard

A comprehensive AI-powered trading bot with real-time model training capabilities, interactive dashboard, and performance monitoring for Indian stock market indices (NIFTY, BANKNIFTY).

## 🎯 Features

### Core Functionality
- **Multi-Model ML Training**: RandomForest, Gradient Boosting, and Neural Networks
- **Real-time Dashboard**: Interactive Dash/Plotly interface for monitoring
- **Multi-timeframe Support**: 15m, 30m, 1h trading intervals
- **Index Trading**: NIFTY and BANKNIFTY support
- **Performance Analytics**: Sharpe ratio, win rate, drawdown analysis
- **Trade Detection Analysis**: Detected vs missed trades visualization

### Advanced Features
- **Automatic Retraining**: Scheduled and performance-based model updates
- **Model Versioning**: Backup and rollback capabilities
- **Telegram Alerts**: Real-time notifications for trades and system status
- **Technical Indicators**: 20+ built-in technical analysis tools
- **Strategy Framework**: Pluggable trading strategy system
- **Risk Management**: Position sizing and drawdown controls

## 🚀 Quick Start

### Prerequisites

Ensure you have Python 3.8+ installed on your system.

### Installation

1. **Clone/Extract the project**:
   ```bash
   # If you have the project files, navigate to the directory
   cd ai-trading-bot
   ```

2. **Install dependencies**:
   ```bash
   pip install fastapi uvicorn dash plotly pandas numpy scikit-learn tensorflow yfinance requests python-multipart schedule joblib
   ```

3. **Set up environment variables** (optional):
   ```bash
   # For Telegram alerts (optional)
   export TELEGRAM_BOT_TOKEN="your_telegram_bot_token"
   export TELEGRAM_CHAT_ID="your_telegram_chat_id"
   
   # For debugging (optional)
   export DEBUG="True"
   export LOG_LEVEL="DEBUG"
   ```

4. **Run the application**:
   ```bash
   python main.py
   