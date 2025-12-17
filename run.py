#!/usr/bin/env python3
"""
Main entry point for the Sales Forecasting Application
"""
import uvicorn
import os

if __name__ == "__main__":
    # Run the FastAPI application
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )