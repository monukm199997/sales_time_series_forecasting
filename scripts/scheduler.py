import schedule
import time
from datetime import datetime
import subprocess
import os

def run_model_training():
    """Run the model training script"""
    try:
        print(f"Starting model training at {datetime.now()}")
        # Run the training script from the app/models directory
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        train_script = os.path.join(script_dir, "app", "models", "train_models.py")
        result = subprocess.run(['python', train_script],
                              capture_output=True, text=True, cwd=script_dir)
        if result.returncode == 0:
            print(f"Model training completed successfully at {datetime.now()}")
            print("STDOUT:", result.stdout)
        else:
            print(f"Model training failed at {datetime.now()}")
            print("STDERR:", result.stderr)
    except Exception as e:
        print(f"Error running model training: {e}")

def is_first_day_of_month():
    """Check if today is the 1st day of the month"""
    return datetime.now().day == 1

def scheduled_training():
    """Run training only on the 1st day of the month"""
    if is_first_day_of_month():
        run_model_training()

def main():
    """Schedule model training to run daily at 2:00 AM, but only execute on 1st of month"""
    # Schedule the job to run every day at 2:00 AM
    schedule.every().day.at("02:00").do(scheduled_training)

    print("Model training scheduler started. Will check daily at 2:00 AM and run training only on the 1st of each month")

    while True:
        schedule.run_pending()
        time.sleep(60)  # Check every minute

if __name__ == "__main__":
    main()