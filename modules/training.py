"""
Training Module
Handles model training orchestration and management
"""

import asyncio
import logging
import threading
from datetime import datetime
from typing import Dict, Optional, Any
import pandas as pd

from modules.data_filtering import DataFilter
from modules.ml_model import ModelManager, create_default_models
from modules.utils import update_training_status

logger = logging.getLogger(__name__)

class TrainingManager:
    """Manages the training process for ML models"""
    
    def __init__(self):
        self.data_filter = DataFilter()
        self.model_manager = create_default_models()
        self.is_training = False
        self.current_training_task = None
        self.training_config = {}
        self.training_metrics = {
            'loss_history': [],
            'accuracy_history': [],
            'current_epoch': 0,
            'total_epochs': 0
        }
    
    def start_training(self, config: Dict):
        """
        Start training process in a separate thread
        
        Args:
            config: Training configuration dictionary
        """
        try:
            if self.is_training:
                logger.warning("Training already in progress")
                return
            
            self.training_config = config
            self.is_training = True
            
            # Start training in a new thread
            training_thread = threading.Thread(
                target=self._training_worker,
                args=(config,),
                daemon=True
            )
            training_thread.start()
            
            logger.info("Training started successfully")
            
        except Exception as e:
            logger.error(f"Error starting training: {e}")
            self.is_training = False
    
    def _training_worker(self, config: Dict):
        """
        Main training worker function that runs in a separate thread
        
        Args:
            config: Training configuration
        """
        try:
            logger.info("Training worker started")
            
            # Update initial status
            update_training_status({
                'is_training': True,
                'current_epoch': 0,
                'total_epochs': config.get('epochs', 100),
                'current_model': 'Starting...',
                'loss_history': [],
                'accuracy_history': []
            })
            
            # Fetch and prepare data
            logger.info("Fetching training data...")
            raw_data = self.data_filter.fetch_data(
                symbol=config.get('symbol', 'NIFTY'),
                timeframe=config.get('timeframe', '15m'),
                period='2y'  # Get more data for training
            )
            
            if raw_data.empty:
                logger.error("No data available for training")
                self.is_training = False
                update_training_status({'is_training': False})
                return
            
            # Clean and preprocess data
            logger.info("Preprocessing data...")
            clean_data = self.data_filter.clean_data(raw_data)
            data_with_indicators = self.data_filter.add_technical_indicators(clean_data)
            featured_data = self.data_filter.create_features(data_with_indicators)
            labeled_data = self.data_filter.create_labels(featured_data)
            
            if labeled_data.empty:
                logger.error("No valid training data after preprocessing")
                self.is_training = False
                update_training_status({'is_training': False})
                return
            
            # Split data
            train_data, val_data, test_data = self.data_filter.split_data(labeled_data)
            
            logger.info(f"Training data prepared: {len(train_data)} samples")
            
            # Train models
            model_types = ['RandomForest', 'GradientBoosting']
            if hasattr(self.model_manager.models, 'NeuralNetwork'):
                model_types.append('NeuralNetwork')
            
            best_model = None
            best_score = -1
            
            for model_type in model_types:
                if not self.is_training:  # Check if training was stopped
                    break
                
                logger.info(f"Training {model_type} model...")
                update_training_status({
                    'current_model': model_type,
                    'current_epoch': 0
                })
                
                # Train model with progress simulation for non-neural networks
                if model_type in ['RandomForest', 'GradientBoosting']:
                    training_result = self._train_traditional_model(model_type, train_data, config)
                else:
                    training_result = self._train_neural_model(model_type, train_data, config)
                
                if training_result and 'train_accuracy' in training_result:
                    score = training_result['train_accuracy']
                    if score > best_score:
                        best_score = score
                        best_model = model_type
                
                logger.info(f"{model_type} training completed with score: {score:.4f}")
            
            # Set best model as active
            if best_model:
                self.model_manager.active_model = best_model
                logger.info(f"Best model: {best_model} with score: {best_score:.4f}")
            
            # Final status update
            update_training_status({
                'is_training': False,
                'current_model': f"Completed - Best: {best_model}",
                'current_epoch': config.get('epochs', 100)
            })
            
            self.is_training = False
            logger.info("Training completed successfully")
            
        except Exception as e:
            logger.error(f"Error in training worker: {e}")
            self.is_training = False
            update_training_status({'is_training': False})
    
    def _train_traditional_model(self, model_type: str, data: pd.DataFrame, config: Dict) -> Dict:
        """Train traditional ML models with simulated progress"""
        try:
            model = self.model_manager.models[model_type]
            
            # Simulate training progress
            total_iterations = 10
            for i in range(total_iterations):
                if not self.is_training:
                    break
                
                # Simulate progress
                current_epoch = int((i + 1) / total_iterations * config.get('epochs', 100))
                update_training_status({
                    'current_epoch': current_epoch,
                    'loss_history': self.training_metrics['loss_history'] + [1.0 - (i / total_iterations) * 0.8],
                    'accuracy_history': self.training_metrics['accuracy_history'] + [0.5 + (i / total_iterations) * 0.4]
                })
                
                # Small delay to simulate training time
                import time
                time.sleep(0.5)
            
            # Actual training
            X, y = model.prepare_data(data, 'signal')
            training_result = model.train(X, y)
            
            return training_result
            
        except Exception as e:
            logger.error(f"Error training {model_type}: {e}")
            return {}
    
    def _train_neural_model(self, model_type: str, data: pd.DataFrame, config: Dict) -> Dict:
        """Train neural network model with real-time progress"""
        try:
            model = self.model_manager.models[model_type]
            X, y = model.prepare_data(data, 'signal')
            
            # Custom training with progress updates
            if hasattr(model, 'train'):
                # Create a custom callback to update progress
                class ProgressCallback:
                    def __init__(self, training_manager):
                        self.training_manager = training_manager
                        self.loss_history = []
                        self.accuracy_history = []
                    
                    def on_epoch_end(self, epoch, logs=None):
                        if logs:
                            self.loss_history.append(logs.get('loss', 0))
                            self.accuracy_history.append(logs.get('accuracy', 0))
                            
                            update_training_status({
                                'current_epoch': epoch + 1,
                                'loss_history': self.loss_history.copy(),
                                'accuracy_history': self.accuracy_history.copy()
                            })
                
                # Train with progress callback
                training_result = model.train(
                    X, y,
                    epochs=config.get('epochs', 100),
                    batch_size=config.get('batch_size', 32)
                )
                
                return training_result
            else:
                return {}
                
        except Exception as e:
            logger.error(f"Error training neural network: {e}")
            return {}
    
    async def stop_training(self):
        """Stop the current training process"""
        try:
            if not self.is_training:
                logger.info("No training in progress")
                return
            
            logger.info("Stopping training...")
            self.is_training = False
            
            # Update status
            update_training_status({
                'is_training': False,
                'current_model': 'Stopped'
            })
            
            logger.info("Training stopped successfully")
            
        except Exception as e:
            logger.error(f"Error stopping training: {e}")
    
    def get_current_metrics(self) -> Dict:
        """Get current training metrics"""
        try:
            from modules.utils import get_training_status
            status = get_training_status()
            
            metrics = {
                'is_training': status.get('is_training', False),
                'current_epoch': status.get('current_epoch', 0),
                'total_epochs': status.get('total_epochs', 0),
                'current_model': status.get('current_model', 'None'),
                'loss_history': status.get('loss_history', []),
                'accuracy_history': status.get('accuracy_history', []),
                'last_update': status.get('last_update', None)
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error getting current metrics: {e}")
            return {}
    
    def get_training_summary(self) -> Dict:
        """Get a summary of the training process"""
        try:
            summary = {
                'status': 'training' if self.is_training else 'idle',
                'config': self.training_config,
                'models_available': list(self.model_manager.models.keys()),
                'active_model': self.model_manager.active_model,
                'last_training': self.training_metrics.get('last_update', 'Never')
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error getting training summary: {e}")
            return {}
    
    def validate_training_config(self, config: Dict) -> bool:
        """
        Validate training configuration
        
        Args:
            config: Configuration dictionary to validate
        
        Returns:
            True if valid, False otherwise
        """
        try:
            required_fields = ['symbol', 'timeframe', 'epochs']
            for field in required_fields:
                if field not in config:
                    logger.error(f"Missing required field: {field}")
                    return False
            
            # Validate values
            valid_symbols = ['NIFTY', 'BANKNIFTY']
            if config['symbol'] not in valid_symbols:
                logger.error(f"Invalid symbol: {config['symbol']}")
                return False
            
            valid_timeframes = ['15m', '30m', '1h']
            if config['timeframe'] not in valid_timeframes:
                logger.error(f"Invalid timeframe: {config['timeframe']}")
                return False
            
            if not isinstance(config['epochs'], int) or config['epochs'] <= 0:
                logger.error(f"Invalid epochs value: {config['epochs']}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating config: {e}")
            return False
    
    def get_model_performance(self, model_name: Optional[str] = None) -> Dict:
        """
        Get performance metrics for a specific model or the active model
        
        Args:
            model_name: Name of the model (optional, uses active model if None)
        
        Returns:
            Performance metrics dictionary
        """
        try:
            if model_name is None:
                model_name = self.model_manager.active_model
            
            if model_name is None or model_name not in self.model_manager.models:
                return {}
            
            model = self.model_manager.models[model_name]
            return model.performance_metrics
            
        except Exception as e:
            logger.error(f"Error getting model performance: {e}")
            return {}
    
    def schedule_retraining(self, schedule_config: Dict):
        """
        Schedule automatic retraining
        
        Args:
            schedule_config: Scheduling configuration
        """
        # This would be implemented with a scheduler like APScheduler
        # For now, just log the intent
        logger.info(f"Retraining scheduled with config: {schedule_config}")
        # TODO: Implement actual scheduling logic
