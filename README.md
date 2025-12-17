# Sales Forecast API

A FastAPI-based sales forecasting system that uses Prophet models to predict item sales.

## Project Structure

```
forecasting/
├── app/                          # Main application package
│   ├── api/                      # API endpoints
│   │   └── main.py              # FastAPI application
│   ├── models/                   # ML models and training
│   │   └── train_models.py      # Model training logic
│   ├── utils/                    # Utility functions
│   │   ├── db.py                # Database connections
│   │   └── data_cleaning.py     # Data preprocessing
│   ├── templates/               # HTML templates
│   └── static/                  # Static files (CSS, JS, images)
├── data/                        # Data files and models
│   ├── models/                  # Trained model files
│   ├── *.csv                    # Forecast data files
│   └── master_models.pkl        # Model index
├── scripts/                     # Utility scripts
│   ├── scheduler.py             # Monthly retraining scheduler
│   ├── run_scheduler.bat        # Windows scheduler starter
│   └── start_services.sh        # Linux/Mac service starter
├── .env                         # Environment variables
├── requirements.txt             # Python dependencies
├── run.py                       # Application entry point
├── train.py                     # Training script entry point
└── README.md                    # This file
```

## Features

- Item-wise sales forecasting using Facebook Prophet
- Multiple forecast frequencies (daily, weekly, monthly)
- Web-based dashboard for visualization
- Automatic model retraining on monthly schedule
- REST API for forecast data
- Clean, modular project structure

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure environment variables in `.env`:
```
DB_HOST=your_db_host
DB_PORT=5432
DB_NAME=your_db_name
DB_USER=your_username
DB_PASS=your_password
```

3. Run initial model training:
```bash
python train.py
```

4. Start the API server:
```bash
python run.py
```

## Production Deployment

### Option 1: Manual Services
Start services separately:

1. Start the API server:
```bash
python run.py
```

2. In another terminal, start the scheduler:
```bash
python scripts/scheduler.py
```

### Option 2: Automated Startup (Linux/Mac)
Use the provided startup script:
```bash
chmod +x scripts/start_services.sh
./scripts/start_services.sh
```

### Option 3: Windows
Use the batch file:
```bash
scripts\run_scheduler.bat
```

### Option 4: Process Manager (Recommended for Production)
Use PM2 or similar process manager to keep services running:

```bash
# Install PM2 globally
npm install -g pm2

# Start API server
pm2 start run.py --name forecast-api

# Start scheduler
pm2 start scripts/scheduler.py --name forecast-scheduler

# Save PM2 configuration
pm2 save

# Set up PM2 to start on boot
pm2 startup
```

## API Endpoints

- `GET /` - Web dashboard
- `GET /items` - List available items
- `POST /predict/` - Get forecasts for date range

## Automatic Training

The system includes a scheduler that automatically retrains models on the 1st of every month at 2:00 AM. This ensures forecasts stay current with the latest sales data.

## Files

- `main.py` - FastAPI server and API endpoints
- `train_models.py` - Model training logic
- `scheduler.py` - Monthly retraining scheduler
- `db.py` - Database connection and queries
- `data_cleaning.py` - Data preprocessing functions
- `templates/forecast.html` - Web dashboard template