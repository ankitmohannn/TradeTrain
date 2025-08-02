"""
Telegram Alerts Module
Handles sending trading alerts and notifications via Telegram Bot API
"""

import logging
import asyncio
import requests
from typing import Dict, List, Optional, Any
from datetime import datetime
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class TelegramConfig:
    """Telegram bot configuration"""
    bot_token: str
    chat_id: str
    enabled: bool = True
    timeout: int = 30

class TelegramAlerts:
    """Telegram alerts manager for trading bot notifications"""
    
    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
        self.enabled = bool(self.bot_token and self.chat_id)
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}"
        self.timeout = 30
        
        if not self.enabled:
            logger.warning("Telegram alerts disabled - missing bot token or chat ID")
        else:
            logger.info("Telegram alerts initialized successfully")
    
    async def send_message(self, message: str, parse_mode: str = "HTML") -> bool:
        """
        Send a message to Telegram
        
        Args:
            message: Message text to send
            parse_mode: Message formatting (HTML, Markdown, or None)
        
        Returns:
            True if message sent successfully, False otherwise
        """
        if not self.enabled:
            logger.debug(f"Telegram disabled - would send: {message}")
            return False
        
        try:
            url = f"{self.base_url}/sendMessage"
            payload = {
                "chat_id": self.chat_id,
                "text": message,
                "parse_mode": parse_mode
            }
            
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            
            logger.info("Telegram message sent successfully")
            return True
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to send Telegram message: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error sending Telegram message: {e}")
            return False
    
    async def send_trade_signal(self, signal_data: Dict) -> bool:
        """
        Send a trading signal alert
        
        Args:
            signal_data: Dictionary containing signal information
        
        Returns:
            True if sent successfully
        """
        try:
            symbol = signal_data.get('symbol', 'Unknown')
            action = signal_data.get('action', 'Unknown')
            price = signal_data.get('price', 0)
            confidence = signal_data.get('confidence', 0)
            timestamp = signal_data.get('timestamp', datetime.now())
            
            # Format timestamp
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            
            message = f"""
🚨 <b>Trading Signal Alert</b> 🚨

📊 <b>Symbol:</b> {symbol}
📈 <b>Action:</b> {action.upper()}
💰 <b>Price:</b> ₹{price:,.2f}
🎯 <b>Confidence:</b> {confidence:.1%}
⏰ <b>Time:</b> {timestamp.strftime('%Y-%m-%d %H:%M:%S')}

#TradingBot #Signal #{symbol}
            """.strip()
            
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Error sending trade signal: {e}")
            return False
    
    async def send_training_update(self, training_data: Dict) -> bool:
        """
        Send a training progress update
        
        Args:
            training_data: Dictionary containing training information
        
        Returns:
            True if sent successfully
        """
        try:
            status = training_data.get('status', 'Unknown')
            model_name = training_data.get('model_name', 'Unknown')
            epoch = training_data.get('current_epoch', 0)
            total_epochs = training_data.get('total_epochs', 0)
            accuracy = training_data.get('accuracy', 0)
            loss = training_data.get('loss', 0)
            
            if status == 'started':
                message = f"""
🤖 <b>Training Started</b> 🤖

📚 <b>Model:</b> {model_name}
🎯 <b>Target Epochs:</b> {total_epochs}
🚀 <b>Status:</b> Training in progress...

#TradingBot #Training
                """.strip()
            
            elif status == 'progress':
                progress = (epoch / total_epochs * 100) if total_epochs > 0 else 0
                message = f"""
📊 <b>Training Progress</b> 📊

📚 <b>Model:</b> {model_name}
🔄 <b>Epoch:</b> {epoch}/{total_epochs} ({progress:.1f}%)
📈 <b>Accuracy:</b> {accuracy:.3f}
📉 <b>Loss:</b> {loss:.6f}

#TradingBot #Training #Progress
                """.strip()
            
            elif status == 'completed':
                message = f"""
✅ <b>Training Completed</b> ✅

📚 <b>Model:</b> {model_name}
🎯 <b>Final Accuracy:</b> {accuracy:.3f}
📉 <b>Final Loss:</b> {loss:.6f}
⏱️ <b>Total Epochs:</b> {total_epochs}

#TradingBot #Training #Completed
                """.strip()
            
            elif status == 'failed':
                error = training_data.get('error', 'Unknown error')
                message = f"""
❌ <b>Training Failed</b> ❌

📚 <b>Model:</b> {model_name}
🔴 <b>Error:</b> {error}
🔄 <b>Epoch:</b> {epoch}/{total_epochs}

#TradingBot #Training #Failed
                """.strip()
            
            else:
                message = f"""
ℹ️ <b>Training Update</b> ℹ️

📚 <b>Model:</b> {model_name}
📊 <b>Status:</b> {status}

#TradingBot #Training
                """.strip()
            
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Error sending training update: {e}")
            return False
    
    async def send_performance_alert(self, performance_data: Dict) -> bool:
        """
        Send a performance alert
        
        Args:
            performance_data: Dictionary containing performance metrics
        
        Returns:
            True if sent successfully
        """
        try:
            sharpe_ratio = performance_data.get('sharpe_ratio', 0)
            win_rate = performance_data.get('win_rate', 0)
            total_return = performance_data.get('total_return', 0)
            max_drawdown = performance_data.get('max_drawdown', 0)
            total_trades = performance_data.get('total_trades', 0)
            
            # Determine alert type based on performance
            if sharpe_ratio < 0.5:
                alert_type = "⚠️ <b>Performance Warning</b> ⚠️"
            elif sharpe_ratio > 1.5:
                alert_type = "🎉 <b>Excellent Performance</b> 🎉"
            else:
                alert_type = "📊 <b>Performance Update</b> 📊"
            
            message = f"""
{alert_type}

📈 <b>Sharpe Ratio:</b> {sharpe_ratio:.3f}
🎯 <b>Win Rate:</b> {win_rate:.1%}
💰 <b>Total Return:</b> {total_return:.1%}
📉 <b>Max Drawdown:</b> {max_drawdown:.1%}
🔄 <b>Total Trades:</b> {total_trades}

#TradingBot #Performance
            """.strip()
            
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Error sending performance alert: {e}")
            return False
    
    async def send_system_alert(self, alert_type: str, message: str, severity: str = "INFO") -> bool:
        """
        Send a system alert
        
        Args:
            alert_type: Type of alert (ERROR, WARNING, INFO)
            message: Alert message
            severity: Severity level
        
        Returns:
            True if sent successfully
        """
        try:
            severity_icons = {
                "ERROR": "🔴",
                "WARNING": "🟡", 
                "INFO": "🟢",
                "CRITICAL": "💀"
            }
            
            icon = severity_icons.get(severity.upper(), "ℹ️")
            
            formatted_message = f"""
{icon} <b>System Alert</b> {icon}

🏷️ <b>Type:</b> {alert_type}
📝 <b>Message:</b> {message}
⏰ <b>Time:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

#TradingBot #System #{severity.upper()}
            """.strip()
            
            return await self.send_message(formatted_message)
            
        except Exception as e:
            logger.error(f"Error sending system alert: {e}")
            return False
    
    async def send_daily_summary(self, summary_data: Dict) -> bool:
        """
        Send daily trading summary
        
        Args:
            summary_data: Dictionary containing daily summary data
        
        Returns:
            True if sent successfully
        """
        try:
            date = summary_data.get('date', datetime.now().date())
            total_signals = summary_data.get('total_signals', 0)
            successful_trades = summary_data.get('successful_trades', 0)
            daily_return = summary_data.get('daily_return', 0)
            active_models = summary_data.get('active_models', [])
            
            success_rate = (successful_trades / total_signals * 100) if total_signals > 0 else 0
            
            message = f"""
📅 <b>Daily Summary - {date}</b> 📅

🔢 <b>Total Signals:</b> {total_signals}
✅ <b>Successful Trades:</b> {successful_trades}
📊 <b>Success Rate:</b> {success_rate:.1f}%
💰 <b>Daily Return:</b> {daily_return:.2%}
🤖 <b>Active Models:</b> {', '.join(active_models)}

#TradingBot #DailySummary
            """.strip()
            
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Error sending daily summary: {e}")
            return False
    
    def test_connection(self) -> bool:
        """
        Test Telegram bot connection
        
        Returns:
            True if connection successful
        """
        if not self.enabled:
            logger.warning("Telegram not configured")
            return False
        
        try:
            url = f"{self.base_url}/getMe"
            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()
            
            bot_info = response.json()
            if bot_info.get('ok'):
                logger.info(f"Telegram bot connected: {bot_info['result']['username']}")
                return True
            else:
                logger.error("Telegram bot connection failed")
                return False
                
        except Exception as e:
            logger.error(f"Error testing Telegram connection: {e}")
            return False
    
    def update_config(self, bot_token: str = None, chat_id: str = None):
        """
        Update Telegram configuration
        
        Args:
            bot_token: New bot token
            chat_id: New chat ID
        """
        if bot_token:
            self.bot_token = bot_token
            self.base_url = f"https://api.telegram.org/bot{self.bot_token}"
        
        if chat_id:
            self.chat_id = chat_id
        
        self.enabled = bool(self.bot_token and self.chat_id)
        
        if self.enabled:
            logger.info("Telegram configuration updated")
        else:
            logger.warning("Telegram alerts disabled due to missing configuration")

# Global instance
telegram_alerts = TelegramAlerts()

# Convenience functions
async def send_trade_alert(signal_data: Dict) -> bool:
    """Send trade signal alert"""
    return await telegram_alerts.send_trade_signal(signal_data)

async def send_training_alert(training_data: Dict) -> bool:
    """Send training update alert"""
    return await telegram_alerts.send_training_update(training_data)

async def send_performance_alert(performance_data: Dict) -> bool:
    """Send performance alert"""
    return await telegram_alerts.send_performance_alert(performance_data)

async def send_system_alert(alert_type: str, message: str, severity: str = "INFO") -> bool:
    """Send system alert"""
    return await telegram_alerts.send_system_alert(alert_type, message, severity)

async def send_daily_summary(summary_data: Dict) -> bool:
    """Send daily summary"""
    return await telegram_alerts.send_daily_summary(summary_data)
