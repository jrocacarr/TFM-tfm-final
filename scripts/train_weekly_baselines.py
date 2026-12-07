"""Train and evaluate the weekly classical baseline models."""
from epipred.weekly_training import run_weekly_experiment


if __name__ == "__main__":
    run_weekly_experiment("configs/weekly_model.yaml")