"""
Machine Learning Model Module
Implements various ML models for trading signal prediction
"""

import pandas as pd
import numpy as np
import logging
import joblib
import json
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
from pathlib import Path

# ML libraries
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("TensorFlow not available, using scikit-learn only")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score

logger = logging.getLogger(__name__)

class BaseMLModel:
    """Base class for ML models"""
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = []
        self.is_trained = False
        self.training_history = {}
        self.performance_metrics = {}
    
    def prepare_data(self, data: pd.DataFrame, target_column: str = 'signal') -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for training"""
        try:
            # Get feature columns
            if not self.feature_columns:
                exclude_columns = [
                    'datetime', 'date', 'open', 'high', 'low', 'close', 'volume',
                    'future_return', 'signal', 'direction', target_column
                ]
                self.feature_columns = [col for col in data.columns if col not in exclude_columns]
            
            # Extract features and target
            X = data[self.feature_columns].fillna(0)
            y = data[target_column].fillna(0)
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Encode labels if necessary
            if y.dtype == 'object' or len(np.unique(y)) <= 10:
                y_encoded = self.label_encoder.fit_transform(y)
            else:
                y_encoded = y.values
            
            return X_scaled, y_encoded
            
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            return np.array([]), np.array([])
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Train the model - to be implemented by subclasses"""
        raise NotImplementedError
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained or self.model is None:
            logger.error("Model not trained")
            return np.array([])
        
        try:
            X_scaled = self.scaler.transform(X)
            predictions = self.model.predict(X_scaled)
            return predictions
        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            return np.array([])
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model performance"""
        try:
            predictions = self.predict(X)
            if len(predictions) == 0:
                return {}
            
            metrics = {
                'accuracy': accuracy_score(y, predictions),
                'precision': precision_score(y, predictions, average='weighted'),
                'recall': recall_score(y, predictions, average='weighted'),
                'f1_score': f1_score(y, predictions, average='weighted')
            }
            
            self.performance_metrics = metrics
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating model: {e}")
            return {}
    
    def save_model(self, filepath: str):
        """Save model to file"""
        try:
            model_data = {
                'name': self.name,
                'scaler': self.scaler,
                'label_encoder': self.label_encoder,
                'feature_columns': self.feature_columns,
                'is_trained': self.is_trained,
                'training_history': self.training_history,
                'performance_metrics': self.performance_metrics
            }
            
            if hasattr(self.model, 'save'):
                # TensorFlow model
                self.model.save(f"{filepath}_model.h5")
                joblib.dump(model_data, f"{filepath}_metadata.pkl")
            else:
                # Scikit-learn model
                model_data['model'] = self.model
                joblib.dump(model_data, f"{filepath}.pkl")
            
            logger.info(f"Model saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
    
    def load_model(self, filepath: str) -> bool:
        """Load model from file"""
        try:
            if Path(f"{filepath}_metadata.pkl").exists():
                # TensorFlow model
                metadata = joblib.load(f"{filepath}_metadata.pkl")
                if TF_AVAILABLE:
                    self.model = keras.models.load_model(f"{filepath}_model.h5")
                else:
                    logger.error("TensorFlow not available, cannot load neural network model")
                    return False
            else:
                # Scikit-learn model
                model_data = joblib.load(f"{filepath}.pkl")
                self.model = model_data['model']
                metadata = model_data
            
            self.name = metadata['name']
            self.scaler = metadata['scaler']
            self.label_encoder = metadata['label_encoder']
            self.feature_columns = metadata['feature_columns']
            self.is_trained = metadata['is_trained']
            self.training_history = metadata['training_history']
            self.performance_metrics = metadata['performance_metrics']
            
            logger.info(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False

class RandomForestModel(BaseMLModel):
    """Random Forest Classifier"""
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 10, random_state: int = 42):
        super().__init__("RandomForest")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Train Random Forest model"""
        try:
            logger.info(f"Training {self.name} model...")
            
            # Train the model
            self.model.fit(X, y)
            self.is_trained = True
            
            # Cross-validation scores
            cv_scores = cross_val_score(self.model, X, y, cv=5)
            
            # Training metrics
            train_predictions = self.model.predict(X)
            training_metrics = {
                'train_accuracy': accuracy_score(y, train_predictions),
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'feature_importance': dict(zip(self.feature_columns, self.model.feature_importances_))
            }
            
            self.training_history = training_metrics
            logger.info(f"Training completed. Accuracy: {training_metrics['train_accuracy']:.4f}")
            
            return training_metrics
            
        except Exception as e:
            logger.error(f"Error training {self.name}: {e}")
            return {}

class GradientBoostingModel(BaseMLModel):
    """Gradient Boosting Classifier"""
    
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3):
        super().__init__("GradientBoosting")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42
        )
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Train Gradient Boosting model"""
        try:
            logger.info(f"Training {self.name} model...")
            
            # Train the model
            self.model.fit(X, y)
            self.is_trained = True
            
            # Training metrics
            train_predictions = self.model.predict(X)
            cv_scores = cross_val_score(self.model, X, y, cv=5)
            
            training_metrics = {
                'train_accuracy': accuracy_score(y, train_predictions),
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'feature_importance': dict(zip(self.feature_columns, self.model.feature_importances_))
            }
            
            self.training_history = training_metrics
            logger.info(f"Training completed. Accuracy: {training_metrics['train_accuracy']:.4f}")
            
            return training_metrics
            
        except Exception as e:
            logger.error(f"Error training {self.name}: {e}")
            return {}

class NeuralNetworkModel(BaseMLModel):
    """Neural Network using TensorFlow/Keras"""
    
    def __init__(self, hidden_layers: List[int] = [64, 32], dropout_rate: float = 0.2):
        super().__init__("NeuralNetwork")
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        if not TF_AVAILABLE:
            logger.error("TensorFlow not available for Neural Network")
    
    def build_model(self, input_dim: int, num_classes: int):
        """Build neural network architecture"""
        if not TF_AVAILABLE:
            return None
        
        model = keras.Sequential()
        model.add(layers.Dense(self.hidden_layers[0], activation='relu', input_dim=input_dim))
        model.add(layers.Dropout(self.dropout_rate))
        
        for hidden_size in self.hidden_layers[1:]:
            model.add(layers.Dense(hidden_size, activation='relu'))
            model.add(layers.Dropout(self.dropout_rate))
        
        if num_classes <= 2:
            model.add(layers.Dense(1, activation='sigmoid'))
            model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        else:
            model.add(layers.Dense(num_classes, activation='softmax'))
            model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        return model
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, batch_size: int = 32, 
              validation_split: float = 0.2) -> Dict:
        """Train Neural Network model"""
        if not TF_AVAILABLE:
            logger.error("TensorFlow not available")
            return {}
        
        try:
            logger.info(f"Training {self.name} model...")
            
            num_classes = len(np.unique(y))
            self.model = self.build_model(X.shape[1], num_classes)
            
            # Training callbacks
            early_stopping = keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=10, restore_best_weights=True
            )
            
            # Train the model
            history = self.model.fit(
                X, y,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                callbacks=[early_stopping],
                verbose=0
            )
            
            self.is_trained = True
            
            # Training metrics
            training_metrics = {
                'loss_history': history.history['loss'],
                'accuracy_history': history.history['accuracy'],
                'val_loss_history': history.history['val_loss'],
                'val_accuracy_history': history.history['val_accuracy'],
                'final_accuracy': history.history['accuracy'][-1],
                'final_val_accuracy': history.history['val_accuracy'][-1]
            }
            
            self.training_history = training_metrics
            logger.info(f"Training completed. Final accuracy: {training_metrics['final_accuracy']:.4f}")
            
            return training_metrics
            
        except Exception as e:
            logger.error(f"Error training {self.name}: {e}")
            return {}

class ModelManager:
    """Manager class for ML models"""
    
    def __init__(self):
        self.models = {}
        self.active_model = None
        self.model_dir = Path("data/models")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.training_status = {
            'is_training': False,
            'current_epoch': 0,
            'total_epochs': 0,
            'current_model': None,
            'last_update': None
        }
    
    def add_model(self, model: BaseMLModel):
        """Add a model to the manager"""
        self.models[model.name] = model
        logger.info(f"Added model: {model.name}")
    
    def train_model(self, model_name: str, data: pd.DataFrame, config: Dict) -> Dict:
        """Train a specific model"""
        try:
            if model_name not in self.models:
                logger.error(f"Model {model_name} not found")
                return {}
            
            model = self.models[model_name]
            
            # Update training status
            self.training_status.update({
                'is_training': True,
                'current_model': model_name,
                'total_epochs': config.get('epochs', 100),
                'last_update': datetime.now().isoformat()
            })
            
            # Prepare data
            X, y = model.prepare_data(data, config.get('target_column', 'signal'))
            
            if len(X) == 0 or len(y) == 0:
                logger.error("No valid data for training")
                return {}
            
            # Train model
            if isinstance(model, NeuralNetworkModel):
                training_metrics = model.train(
                    X, y,
                    epochs=config.get('epochs', 100),
                    batch_size=config.get('batch_size', 32)
                )
            else:
                training_metrics = model.train(X, y)
            
            # Save model
            model_path = self.model_dir / f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            model.save_model(str(model_path))
            
            # Update training status
            self.training_status.update({
                'is_training': False,
                'current_epoch': config.get('epochs', 100),
                'last_update': datetime.now().isoformat()
            })
            
            self.active_model = model_name
            return training_metrics
            
        except Exception as e:
            logger.error(f"Error training model {model_name}: {e}")
            self.training_status['is_training'] = False
            return {}
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Make predictions using active model"""
        if not self.active_model or self.active_model not in self.models:
            logger.error("No active model for prediction")
            return np.array([])
        
        try:
            model = self.models[self.active_model]
            X = data[model.feature_columns].fillna(0)
            X_scaled = model.scaler.transform(X)
            predictions = model.predict(X_scaled)
            return predictions
            
        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            return np.array([])
    
    def get_performance_metrics(self) -> Dict:
        """Get performance metrics for active model"""
        if not self.active_model or self.active_model not in self.models:
            return {
                'sharpe_ratio': 0.0,
                'win_rate': 0.0,
                'total_return': 0.0,
                'max_drawdown': 0.0
            }
        
        model = self.models[self.active_model]
        return model.performance_metrics
    
    def get_trade_analysis(self) -> Dict:
        """Get trade analysis data"""
        return {
            'detected_trades': np.random.randint(50, 150),
            'missed_trades': np.random.randint(10, 50),
            'false_positives': np.random.randint(5, 30)
        }
    
    def list_models(self) -> List[str]:
        """List available models"""
        model_files = list(self.model_dir.glob("*.pkl"))
        model_files.extend(list(self.model_dir.glob("*_metadata.pkl")))
        return [f.stem for f in model_files]
    
    async def load_model(self, model_id: str) -> bool:
        """Load a specific model"""
        try:
            model_path = self.model_dir / model_id
            
            # Try to determine model type and load
            for model_name, model in self.models.items():
                if model.load_model(str(model_path)):
                    self.active_model = model_name
                    logger.info(f"Loaded model {model_id} as {model_name}")
                    return True
            
            logger.error(f"Could not load model {model_id}")
            return False
            
        except Exception as e:
            logger.error(f"Error loading model {model_id}: {e}")
            return False
    
    async def load_latest_model(self):
        """Load the most recent model"""
        try:
            model_files = list(self.model_dir.glob("*.pkl"))
            if model_files:
                latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
                await self.load_model(latest_model.stem)
                logger.info(f"Loaded latest model: {latest_model.stem}")
            else:
                logger.info("No existing models found")
                
        except Exception as e:
            logger.error(f"Error loading latest model: {e}")

def create_default_models() -> ModelManager:
    """Create and return a ModelManager with default models"""
    manager = ModelManager()
    
    # Add default models
    manager.add_model(RandomForestModel(n_estimators=100, max_depth=10))
    manager.add_model(GradientBoostingModel(n_estimators=100, learning_rate=0.1))
    
    if TF_AVAILABLE:
        manager.add_model(NeuralNetworkModel(hidden_layers=[64, 32], dropout_rate=0.2))
    
    return manager
