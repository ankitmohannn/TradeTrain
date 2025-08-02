"""
AI Trading Bot - Main Application Entry Point
Starts both the FastAPI backend and Dash dashboard in separate threads
"""

import threading
import time
import uvicorn
import logging
from pathlib import Path

from app.api import app as fastapi_app
from app.dashboard import create_dashboard
from modules.utils import setup_logging
from config.settings import API_HOST, API_PORT, DASHBOARD_HOST, DASHBOARD_PORT

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

def run_fastapi():
    """Run FastAPI backend server"""
    try:
        logger.info(f"Starting FastAPI server on {API_HOST}:{API_PORT}")
        uvicorn.run(
            fastapi_app,
            host=API_HOST,
            port=API_PORT,
            log_level="info"
        )
    except Exception as e:
        logger.error(f"Error starting FastAPI server: {e}")

def run_dashboard():
    """Run Dash dashboard"""
    try:
        logger.info(f"Starting Dashboard on {DASHBOARD_HOST}:{DASHBOARD_PORT}")
        dashboard_app = create_dashboard()
        dashboard_app.run(
            host=DASHBOARD_HOST,
            port=DASHBOARD_PORT,
            debug=False
        )
    except Exception as e:
        logger.error(f"Error starting Dashboard: {e}")

def main():
    """Main application entry point"""
    logger.info("Initializing AI Trading Bot...")
    
    # Create necessary directories
    Path("data/models").mkdir(parents=True, exist_ok=True)
    Path("data/historical").mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(parents=True, exist_ok=True)
    
    # Start FastAPI in a separate thread
    fastapi_thread = threading.Thread(target=run_fastapi, daemon=True)
    fastapi_thread.start()
    
    # Give FastAPI time to start
    time.sleep(2)
    
    # Start Dashboard in the main thread
    run_dashboard()

if __name__ == "__main__":
    main()
