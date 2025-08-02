"""
Strategy Module
Implements various trading strategies and signal generation logic
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

class BaseStrategy(ABC):
    """Base class for all trading strategies"""
    
    def __init__(self, name: str):
        self.name = name
        self.signals = []
        self.performance_metrics = {}
    
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals based on data"""
        pass
    
    @abstractmethod
    def calculate_metrics(self, data: pd.DataFrame) -> Dict:
        """Calculate strategy performance metrics"""
        pass

class MovingAverageCrossoverStrategy(BaseStrategy):
    """Moving Average Crossover Strategy"""
    
    def __init__(self, fast_period: int = 10, slow_period: int = 20):
        super().__init__("MA_Crossover")
        self.fast_period = fast_period
        self.slow_period = slow_period
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate signals based on moving average crossover
        
        Args:
            data: DataFrame with OHLCV data
        
        Returns:
            DataFrame with signals
        """
        try:
            df = data.copy()
            
            # Calculate moving averages
            df['ma_fast'] = df['close'].rolling(window=self.fast_period).mean()
            df['ma_slow'] = df['close'].rolling(window=self.slow_period).mean()
            
            # Generate signals
            df['signal'] = 0
            df['position'] = 0
            
            # Buy signal when fast MA crosses above slow MA
            df.loc[df['ma_fast'] > df['ma_slow'], 'signal'] = 1
            # Sell signal when fast MA crosses below slow MA
            df.loc[df['ma_fast'] < df['ma_slow'], 'signal'] = -1
            
            # Calculate position changes
            df['signal_change'] = df['signal'].diff()
            df.loc[df['signal_change'] > 0, 'position'] = 1  # Enter long
            df.loc[df['signal_change'] < 0, 'position'] = -1  # Exit/Enter short
            
            logger.info(f"Generated {len(df[df['position'] != 0])} signals")
            return df
            
        except Exception as e:
            logger.error(f"Error generating MA crossover signals: {e}")
            return data
    
    def calculate_metrics(self, data: pd.DataFrame) -> Dict:
        """Calculate strategy performance metrics"""
        try:
            df = data.copy()
            
            if 'position' not in df.columns:
                return {}
            
            # Calculate returns
            df['returns'] = df['close'].pct_change()
            df['strategy_returns'] = df['returns'] * df['signal'].shift(1)
            
            # Performance metrics
            total_return = (1 + df['strategy_returns']).prod() - 1
            sharpe_ratio = df['strategy_returns'].mean() / df['strategy_returns'].std() * np.sqrt(252)
            
            # Win rate
            winning_trades = df[df['strategy_returns'] > 0]
            total_trades = df[df['strategy_returns'] != 0]
            win_rate = len(winning_trades) / len(total_trades) if len(total_trades) > 0 else 0
            
            # Maximum drawdown
            cumulative_returns = (1 + df['strategy_returns']).cumprod()
            rolling_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - rolling_max) / rolling_max
            max_drawdown = drawdown.min()
            
            metrics = {
                'total_return': total_return,
                'sharpe_ratio': sharpe_ratio,
                'win_rate': win_rate,
                'max_drawdown': max_drawdown,
                'total_trades': len(total_trades)
            }
            
            self.performance_metrics = metrics
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating MA strategy metrics: {e}")
            return {}

class RSIStrategy(BaseStrategy):
    """RSI-based Trading Strategy"""
    
    def __init__(self, period: int = 14, oversold: float = 30, overbought: float = 70):
        super().__init__("RSI_Strategy")
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on RSI levels"""
        try:
            df = data.copy()
            
            # Calculate RSI if not present
            if 'rsi' not in df.columns:
                delta = df['close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=self.period).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=self.period).mean()
                rs = gain / loss
                df['rsi'] = 100 - (100 / (1 + rs))
            
            # Generate signals
            df['signal'] = 0
            df['position'] = 0
            
            # Buy signal when RSI is oversold
            df.loc[df['rsi'] < self.oversold, 'signal'] = 1
            # Sell signal when RSI is overbought
            df.loc[df['rsi'] > self.overbought, 'signal'] = -1
            
            # Calculate position changes
            df['signal_change'] = df['signal'].diff()
            df.loc[df['signal_change'] > 0, 'position'] = 1
            df.loc[df['signal_change'] < 0, 'position'] = -1
            
            logger.info(f"Generated {len(df[df['position'] != 0])} RSI signals")
            return df
            
        except Exception as e:
            logger.error(f"Error generating RSI signals: {e}")
            return data
    
    def calculate_metrics(self, data: pd.DataFrame) -> Dict:
        """Calculate RSI strategy performance metrics"""
        try:
            df = data.copy()
            
            if 'position' not in df.columns:
                return {}
            
            # Calculate returns
            df['returns'] = df['close'].pct_change()
            df['strategy_returns'] = df['returns'] * df['signal'].shift(1)
            
            # Performance metrics
            total_return = (1 + df['strategy_returns']).prod() - 1
            sharpe_ratio = df['strategy_returns'].mean() / df['strategy_returns'].std() * np.sqrt(252)
            
            # Win rate
            winning_trades = df[df['strategy_returns'] > 0]
            total_trades = df[df['strategy_returns'] != 0]
            win_rate = len(winning_trades) / len(total_trades) if len(total_trades) > 0 else 0
            
            # Maximum drawdown
            cumulative_returns = (1 + df['strategy_returns']).cumprod()
            rolling_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - rolling_max) / rolling_max
            max_drawdown = drawdown.min()
            
            metrics = {
                'total_return': total_return,
                'sharpe_ratio': sharpe_ratio,
                'win_rate': win_rate,
                'max_drawdown': max_drawdown,
                'total_trades': len(total_trades)
            }
            
            self.performance_metrics = metrics
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating RSI strategy metrics: {e}")
            return {}

class MACDStrategy(BaseStrategy):
    """MACD-based Trading Strategy"""
    
    def __init__(self, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9):
        super().__init__("MACD_Strategy")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on MACD crossover"""
        try:
            df = data.copy()
            
            # Calculate MACD if not present
            if 'macd' not in df.columns:
                ema_fast = df['close'].ewm(span=self.fast_period).mean()
                ema_slow = df['close'].ewm(span=self.slow_period).mean()
                df['macd'] = ema_fast - ema_slow
                df['macd_signal'] = df['macd'].ewm(span=self.signal_period).mean()
                df['macd_histogram'] = df['macd'] - df['macd_signal']
            
            # Generate signals
            df['signal'] = 0
            df['position'] = 0
            
            # Buy signal when MACD crosses above signal line
            df.loc[df['macd'] > df['macd_signal'], 'signal'] = 1
            # Sell signal when MACD crosses below signal line
            df.loc[df['macd'] < df['macd_signal'], 'signal'] = -1
            
            # Calculate position changes
            df['signal_change'] = df['signal'].diff()
            df.loc[df['signal_change'] > 0, 'position'] = 1
            df.loc[df['signal_change'] < 0, 'position'] = -1
            
            logger.info(f"Generated {len(df[df['position'] != 0])} MACD signals")
            return df
            
        except Exception as e:
            logger.error(f"Error generating MACD signals: {e}")
            return data
    
    def calculate_metrics(self, data: pd.DataFrame) -> Dict:
        """Calculate MACD strategy performance metrics"""
        try:
            df = data.copy()
            
            if 'position' not in df.columns:
                return {}
            
            # Calculate returns
            df['returns'] = df['close'].pct_change()
            df['strategy_returns'] = df['returns'] * df['signal'].shift(1)
            
            # Performance metrics
            total_return = (1 + df['strategy_returns']).prod() - 1
            sharpe_ratio = df['strategy_returns'].mean() / df['strategy_returns'].std() * np.sqrt(252)
            
            # Win rate
            winning_trades = df[df['strategy_returns'] > 0]
            total_trades = df[df['strategy_returns'] != 0]
            win_rate = len(winning_trades) / len(total_trades) if len(total_trades) > 0 else 0
            
            # Maximum drawdown
            cumulative_returns = (1 + df['strategy_returns']).cumprod()
            rolling_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - rolling_max) / rolling_max
            max_drawdown = drawdown.min()
            
            metrics = {
                'total_return': total_return,
                'sharpe_ratio': sharpe_ratio,
                'win_rate': win_rate,
                'max_drawdown': max_drawdown,
                'total_trades': len(total_trades)
            }
            
            self.performance_metrics = metrics
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating MACD strategy metrics: {e}")
            return {}

class StrategyManager:
    """Manager class for multiple trading strategies"""
    
    def __init__(self):
        self.strategies = {}
        self.results = {}
    
    def add_strategy(self, strategy: BaseStrategy):
        """Add a strategy to the manager"""
        self.strategies[strategy.name] = strategy
        logger.info(f"Added strategy: {strategy.name}")
    
    def run_strategy(self, strategy_name: str, data: pd.DataFrame) -> pd.DataFrame:
        """Run a specific strategy on data"""
        try:
            if strategy_name not in self.strategies:
                logger.error(f"Strategy {strategy_name} not found")
                return data
            
            strategy = self.strategies[strategy_name]
            result = strategy.generate_signals(data)
            metrics = strategy.calculate_metrics(result)
            
            self.results[strategy_name] = {
                'data': result,
                'metrics': metrics
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error running strategy {strategy_name}: {e}")
            return data
    
    def run_all_strategies(self, data: pd.DataFrame) -> Dict:
        """Run all strategies on data"""
        results = {}
        
        for strategy_name in self.strategies:
            result = self.run_strategy(strategy_name, data)
            results[strategy_name] = result
        
        return results
    
    def compare_strategies(self) -> pd.DataFrame:
        """Compare performance of all strategies"""
        try:
            comparison_data = []
            
            for strategy_name, result in self.results.items():
                metrics = result['metrics']
                metrics['strategy'] = strategy_name
                comparison_data.append(metrics)
            
            if comparison_data:
                comparison_df = pd.DataFrame(comparison_data)
                comparison_df = comparison_df.sort_values('sharpe_ratio', ascending=False)
                return comparison_df
            else:
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error comparing strategies: {e}")
            return pd.DataFrame()
    
    def get_best_strategy(self, metric: str = 'sharpe_ratio') -> Optional[str]:
        """Get the best performing strategy based on a metric"""
        try:
            if not self.results:
                return None
            
            best_strategy = None
            best_value = float('-inf')
            
            for strategy_name, result in self.results.items():
                metrics = result['metrics']
                if metric in metrics:
                    value = metrics[metric]
                    if value > best_value:
                        best_value = value
                        best_strategy = strategy_name
            
            return best_strategy
            
        except Exception as e:
            logger.error(f"Error finding best strategy: {e}")
            return None

def create_default_strategies() -> StrategyManager:
    """Create and return a StrategyManager with default strategies"""
    manager = StrategyManager()
    
    # Add default strategies
    manager.add_strategy(MovingAverageCrossoverStrategy(fast_period=5, slow_period=20))
    manager.add_strategy(MovingAverageCrossoverStrategy(fast_period=10, slow_period=30))
    manager.add_strategy(RSIStrategy(period=14, oversold=30, overbought=70))
    manager.add_strategy(MACDStrategy(fast_period=12, slow_period=26, signal_period=9))
    
    return manager
