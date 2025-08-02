"""
Retraining Module
Handles automatic model retraining and model versioning
"""

import logging
import asyncio
import schedule
import time
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
import pandas as pd
from pathlib import Path

from modules.training import TrainingManager
from modules.utils import get_training_status, save_config, load_config

logger = logging.getLogger(__name__)

class RetrainingScheduler:
    """Manages scheduled retraining of models"""
    
    def __init__(self, training_manager: TrainingManager):
        self.training_manager = training_manager
        self.scheduler_thread = None
        self.is_running = False
        self.retraining_config = self._load_retraining_config()
        self.performance_threshold = 0.7  # Minimum performance to trigger retraining
        self.last_performance_check = None
        self.retraining_history = []
    
    def _load_retraining_config(self) -> Dict:
        """Load retraining configuration"""
        default_config = {
            'enabled': False,
            'frequency': 'daily',  # daily, weekly, monthly
            'time': '02:00',  # Time to run retraining
            'performance_threshold': 0.7,
            'min_data_points': 1000,
            'backup_models': True,
            'max_model_versions': 5
        }
        
        config = load_config('config/retraining_config.json')
        return {**default_config, **config}
    
    def start_scheduler(self):
        """Start the retraining scheduler"""
        try:
            if self.is_running:
                logger.warning("Scheduler already running")
                return
            
            self.is_running = True
            
            # Setup scheduled jobs
            self._setup_scheduled_jobs()
            
            # Start scheduler thread
            self.scheduler_thread = threading.Thread(
                target=self._scheduler_worker,
                daemon=True
            )
            self.scheduler_thread.start()
            
            logger.info("Retraining scheduler started")
            
        except Exception as e:
            logger.error(f"Error starting scheduler: {e}")
            self.is_running = False
    
    def stop_scheduler(self):
        """Stop the retraining scheduler"""
        try:
            self.is_running = False
            schedule.clear()
            logger.info("Retraining scheduler stopped")
            
        except Exception as e:
            logger.error(f"Error stopping scheduler: {e}")
    
    def _setup_scheduled_jobs(self):
        """Setup scheduled retraining jobs"""
        try:
            if not self.retraining_config['enabled']:
                logger.info("Retraining is disabled")
                return
            
            frequency = self.retraining_config['frequency']
            time_str = self.retraining_config['time']
            
            if frequency == 'daily':
                schedule.every().day.at(time_str).do(self._scheduled_retrain)
            elif frequency == 'weekly':
                schedule.every().week.at(time_str).do(self._scheduled_retrain)
            elif frequency == 'monthly':
                # Approximate monthly scheduling (every 30 days)
                schedule.every(30).days.at(time_str).do(self._scheduled_retrain)
            
            # Performance-based retraining check every hour
            schedule.every().hour.do(self._check_performance_trigger)
            
            logger.info(f"Scheduled retraining: {frequency} at {time_str}")
            
        except Exception as e:
            logger.error(f"Error setting up scheduled jobs: {e}")
    
    def _scheduler_worker(self):
        """Main scheduler worker thread"""
        try:
            while self.is_running:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
                
        except Exception as e:
            logger.error(f"Error in scheduler worker: {e}")
    
    def _scheduled_retrain(self):
        """Execute scheduled retraining"""
        try:
            logger.info("Starting scheduled retraining...")
            
            # Check if already training
            status = get_training_status()
            if status.get('is_training', False):
                logger.warning("Training already in progress, skipping scheduled retraining")
                return
            
            # Check data availability
            if not self._check_data_availability():
                logger.warning("Insufficient data for retraining")
                return
            
            # Backup current model if enabled
            if self.retraining_config['backup_models']:
                self._backup_current_model()
            
            # Start retraining
            retrain_config = self._create_retraining_config()
            self.training_manager.start_training(retrain_config)
            
            # Log retraining event
            self.retraining_history.append({
                'timestamp': datetime.now().isoformat(),
                'type': 'scheduled',
                'config': retrain_config,
                'trigger': f"Scheduled {self.retraining_config['frequency']}"
            })
            
            logger.info("Scheduled retraining initiated")
            
        except Exception as e:
            logger.error(f"Error in scheduled retraining: {e}")
    
    def _check_performance_trigger(self):
        """Check if performance-based retraining should be triggered"""
        try:
            # Get current model performance
            performance = self.training_manager.get_model_performance()
            
            if not performance:
                return
            
            # Check if performance is below threshold
            current_accuracy = performance.get('train_accuracy', 0)
            if current_accuracy < self.performance_threshold:
                logger.warning(f"Model performance below threshold: {current_accuracy:.4f}")
                self._trigger_performance_retrain(current_accuracy)
            
            self.last_performance_check = datetime.now()
            
        except Exception as e:
            logger.error(f"Error checking performance trigger: {e}")
    
    def _trigger_performance_retrain(self, performance_score: float):
        """Trigger retraining due to poor performance"""
        try:
            logger.info("Triggering performance-based retraining...")
            
            # Check if already training
            status = get_training_status()
            if status.get('is_training', False):
                logger.warning("Training already in progress")
                return
            
            # Backup current model
            if self.retraining_config['backup_models']:
                self._backup_current_model()
            
            # Start retraining
            retrain_config = self._create_retraining_config()
            self.training_manager.start_training(retrain_config)
            
            # Log retraining event
            self.retraining_history.append({
                'timestamp': datetime.now().isoformat(),
                'type': 'performance',
                'config': retrain_config,
                'trigger': f"Performance below threshold: {performance_score:.4f}"
            })
            
            logger.info("Performance-based retraining initiated")
            
        except Exception as e:
            logger.error(f"Error triggering performance retraining: {e}")
    
    def _check_data_availability(self) -> bool:
        """Check if sufficient data is available for retraining"""
        try:
            from modules.data_filtering import DataFilter
            
            data_filter = DataFilter()
            
            # Check data for default symbols and timeframes
            for symbol in ['NIFTY', 'BANKNIFTY']:
                for timeframe in ['15m', '30m', '1h']:
                    data = data_filter.fetch_data(symbol, timeframe, period='1y')
                    if len(data) < self.retraining_config['min_data_points']:
                        logger.warning(f"Insufficient data for {symbol} {timeframe}: {len(data)} points")
                        return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking data availability: {e}")
            return False
    
    def _backup_current_model(self):
        """Backup the current active model"""
        try:
            if not self.training_manager.model_manager.active_model:
                logger.warning("No active model to backup")
                return
            
            active_model_name = self.training_manager.model_manager.active_model
            backup_dir = Path("data/models/backups")
            backup_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_filename = f"{active_model_name}_backup_{timestamp}"
            backup_path = backup_dir / backup_filename
            
            # Save current model as backup
            active_model = self.training_manager.model_manager.models[active_model_name]
            active_model.save_model(str(backup_path))
            
            # Clean up old backups
            self._cleanup_old_backups(backup_dir)
            
            logger.info(f"Model backed up to {backup_path}")
            
        except Exception as e:
            logger.error(f"Error backing up model: {e}")
    
    def _cleanup_old_backups(self, backup_dir: Path):
        """Clean up old model backups"""
        try:
            max_versions = self.retraining_config['max_model_versions']
            backup_files = list(backup_dir.glob("*.pkl"))
            backup_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            # Remove old backups
            for old_backup in backup_files[max_versions:]:
                old_backup.unlink()
                logger.info(f"Removed old backup: {old_backup.name}")
                
        except Exception as e:
            logger.error(f"Error cleaning up old backups: {e}")
    
    def _create_retraining_config(self) -> Dict:
        """Create configuration for retraining"""
        return {
            'symbol': 'NIFTY',
            'timeframe': '15m',
            'epochs': 50,  # Fewer epochs for retraining
            'batch_size': 32,
            'learning_rate': 0.001,
            'retrain': True
        }
    
    def manual_retrain(self, config: Optional[Dict] = None):
        """Manually trigger retraining"""
        try:
            logger.info("Manual retraining triggered...")
            
            # Check if already training
            status = get_training_status()
            if status.get('is_training', False):
                logger.warning("Training already in progress")
                return False
            
            # Use provided config or create default
            retrain_config = config or self._create_retraining_config()
            
            # Backup current model
            if self.retraining_config['backup_models']:
                self._backup_current_model()
            
            # Start retraining
            self.training_manager.start_training(retrain_config)
            
            # Log retraining event
            self.retraining_history.append({
                'timestamp': datetime.now().isoformat(),
                'type': 'manual',
                'config': retrain_config,
                'trigger': 'Manual trigger'
            })
            
            logger.info("Manual retraining initiated")
            return True
            
        except Exception as e:
            logger.error(f"Error in manual retraining: {e}")
            return False
    
    def get_retraining_status(self) -> Dict:
        """Get current retraining scheduler status"""
        try:
            status = {
                'scheduler_running': self.is_running,
                'config': self.retraining_config,
                'last_performance_check': self.last_performance_check.isoformat() if self.last_performance_check else None,
                'retraining_history_count': len(self.retraining_history),
                'next_scheduled': self._get_next_scheduled_time()
            }
            
            return status
            
        except Exception as e:
            logger.error(f"Error getting retraining status: {e}")
            return {}
    
    def _get_next_scheduled_time(self) -> Optional[str]:
        """Get the next scheduled retraining time"""
        try:
            if not self.retraining_config['enabled']:
                return None
            
            next_run = schedule.next_run()
            if next_run:
                return next_run.isoformat()
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting next scheduled time: {e}")
            return None
    
    def update_config(self, new_config: Dict):
        """Update retraining configuration"""
        try:
            self.retraining_config.update(new_config)
            save_config(self.retraining_config, 'config/retraining_config.json')
            
            # Restart scheduler with new config
            if self.is_running:
                self.stop_scheduler()
                self.start_scheduler()
            
            logger.info("Retraining configuration updated")
            
        except Exception as e:
            logger.error(f"Error updating retraining config: {e}")
    
    def get_retraining_history(self, limit: Optional[int] = None) -> List[Dict]:
        """Get retraining history"""
        try:
            if limit:
                return self.retraining_history[-limit:]
            return self.retraining_history
            
        except Exception as e:
            logger.error(f"Error getting retraining history: {e}")
            return []

class ModelVersionManager:
    """Manages model versions and rollbacks"""
    
    def __init__(self):
        self.model_dir = Path("data/models")
        self.version_file = self.model_dir / "versions.json"
        self.versions = self._load_versions()
    
    def _load_versions(self) -> Dict:
        """Load model version information"""
        try:
            if self.version_file.exists():
                with open(self.version_file, 'r') as f:
                    import json
                    return json.load(f)
            return {}
        except Exception as e:
            logger.error(f"Error loading versions: {e}")
            return {}
    
    def _save_versions(self):
        """Save model version information"""
        try:
            with open(self.version_file, 'w') as f:
                import json
                json.dump(self.versions, f, indent=4)
        except Exception as e:
            logger.error(f"Error saving versions: {e}")
    
    def register_model_version(self, model_name: str, performance_metrics: Dict):
        """Register a new model version"""
        try:
            version_id = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            if model_name not in self.versions:
                self.versions[model_name] = {}
            
            self.versions[model_name][version_id] = {
                'timestamp': datetime.now().isoformat(),
                'performance': performance_metrics,
                'is_active': True
            }
            
            # Mark other versions as inactive
            for v_id in self.versions[model_name]:
                if v_id != version_id:
                    self.versions[model_name][v_id]['is_active'] = False
            
            self._save_versions()
            logger.info(f"Registered new version {version_id} for model {model_name}")
            
        except Exception as e:
            logger.error(f"Error registering model version: {e}")
    
    def rollback_to_version(self, model_name: str, version_id: str) -> bool:
        """Rollback to a specific model version"""
        try:
            if model_name not in self.versions or version_id not in self.versions[model_name]:
                logger.error(f"Version {version_id} not found for model {model_name}")
                return False
            
            # Set the specified version as active
            for v_id in self.versions[model_name]:
                self.versions[model_name][v_id]['is_active'] = (v_id == version_id)
            
            self._save_versions()
            logger.info(f"Rolled back to version {version_id} for model {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error rolling back model version: {e}")
            return False
    
    def get_model_versions(self, model_name: str) -> List[Dict]:
        """Get all versions for a model"""
        try:
            if model_name not in self.versions:
                return []
            
            versions = []
            for version_id, info in self.versions[model_name].items():
                version_info = {
                    'version_id': version_id,
                    **info
                }
                versions.append(version_info)
            
            # Sort by timestamp (newest first)
            versions.sort(key=lambda x: x['timestamp'], reverse=True)
            return versions
            
        except Exception as e:
            logger.error(f"Error getting model versions: {e}")
            return []
    
    def cleanup_old_versions(self, model_name: str, keep_versions: int = 5):
        """Clean up old model versions"""
        try:
            if model_name not in self.versions:
                return
            
            versions = list(self.versions[model_name].keys())
            versions.sort(key=lambda x: self.versions[model_name][x]['timestamp'], reverse=True)
            
            # Remove old versions
            for old_version in versions[keep_versions:]:
                # Remove from filesystem
                model_files = list(self.model_dir.glob(f"{model_name}_{old_version}*"))
                for model_file in model_files:
                    model_file.unlink()
                
                # Remove from version tracking
                del self.versions[model_name][old_version]
            
            self._save_versions()
            logger.info(f"Cleaned up old versions for model {model_name}")
            
        except Exception as e:
            logger.error(f"Error cleaning up old versions: {e}")
