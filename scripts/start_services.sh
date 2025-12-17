#!/bin/bash

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Start the FastAPI server in the background
echo "Starting FastAPI server..."
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
FASTAPI_PID=$!

# Wait a moment for the server to start
sleep 5

# Start the scheduler in the background
echo "Starting model training scheduler..."
python scripts/scheduler.py &
SCHEDULER_PID=$!

echo "Services started successfully!"
echo "FastAPI server PID: $FASTAPI_PID"
echo "Scheduler PID: $SCHEDULER_PID"
echo ""
echo "To stop services, run: kill $FASTAPI_PID $SCHEDULER_PID"

# Keep the script running
wait