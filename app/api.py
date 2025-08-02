"""
FastAPI Backend for AI Trading Bot Training Server
Provides REST API endpoints for training control and model management
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional
import logging
import asyncio
import json
from datetime import datetime

from modules.training import TrainingManager
from modules.ml_model import ModelManager
from modules.utils import get_training_status, update_training_status
from config.settings import ALLOWED_ORIGINS

# Setup logging
logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="AI Trading Bot API",
    description="Backend API for AI Trading Bot Training and Management",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global training manager
training_manager = TrainingManager()
model_manager = ModelManager()

# Pydantic models
class TrainingConfig(BaseModel):
    symbol: str = "NIFTY"
    timeframe: str = "15m"
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001

class TrainingResponse(BaseModel):
    status: str
    message: str
    data: Optional[Dict] = None

@app.on_event("startup")
async def startup_event():
    """Initialize application on startup"""
    logger.info("Starting AI Trading Bot API...")
    # Load existing model if available
    await model_manager.load_latest_model()

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "AI Trading Bot API", "status": "running"}

@app.get("/status")
async def get_status():
    """Get current training and system status"""
    try:
        status = get_training_status()
        return TrainingResponse(
            status="success",
            message="Status retrieved successfully",
            data=status
        )
    except Exception as e:
        logger.error(f"Error getting status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/training/start")
async def start_training(config: TrainingConfig, background_tasks: BackgroundTasks):
    """Start model training with specified configuration"""
    try:
        current_status = get_training_status()
        if current_status.get("is_training", False):
            raise HTTPException(status_code=400, detail="Training is already in progress")
        
        # Start training in background
        background_tasks.add_task(training_manager.start_training, config.dict())
        
        return TrainingResponse(
            status="success",
            message="Training started successfully",
            data={"config": config.dict()}
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting training: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/training/stop")
async def stop_training():
    """Stop current training process"""
    try:
        await training_manager.stop_training()
        return TrainingResponse(
            status="success",
            message="Training stopped successfully"
        )
    except Exception as e:
        logger.error(f"Error stopping training: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/training/metrics")
async def get_training_metrics():
    """Get current training metrics"""
    try:
        metrics = training_manager.get_current_metrics()
        return TrainingResponse(
            status="success",
            message="Metrics retrieved successfully",
            data=metrics
        )
    except Exception as e:
        logger.error(f"Error getting metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
async def list_models():
    """List available trained models"""
    try:
        models = model_manager.list_models()
        return TrainingResponse(
            status="success",
            message="Models retrieved successfully",
            data={"models": models}
        )
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/{model_id}/load")
async def load_model(model_id: str):
    """Load a specific model"""
    try:
        success = await model_manager.load_model(model_id)
        if success:
            return TrainingResponse(
                status="success",
                message=f"Model {model_id} loaded successfully"
            )
        else:
            raise HTTPException(status_code=404, detail="Model not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/performance")
async def get_performance_metrics():
    """Get model performance metrics"""
    try:
        performance = model_manager.get_performance_metrics()
        return TrainingResponse(
            status="success",
            message="Performance metrics retrieved successfully",
            data=performance
        )
    except Exception as e:
        logger.error(f"Error getting performance metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/trades/analysis")
async def get_trade_analysis():
    """Get trade detection vs missed trades analysis"""
    try:
        analysis = model_manager.get_trade_analysis()
        return TrainingResponse(
            status="success",
            message="Trade analysis retrieved successfully",
            data=analysis
        )
    except Exception as e:
        logger.error(f"Error getting trade analysis: {e}")
        raise HTTPException(status_code=500, detail=str(e))
