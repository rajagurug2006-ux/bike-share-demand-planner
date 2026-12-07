"""Configuration constants for the Bike-Share Demand Planner."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_HOUR_CSV = DATA_RAW_DIR / "hour.csv"

# Chronological split boundaries (last 28 days of 2011-2012 held out for test)
TEST_DAYS = 28
VAL_DAYS = 28  # Immediate 28 days preceding the test period for hyperparameter tuning

TEST_START_DATE = "2012-12-04"
TEST_END_DATE = "2012-12-31"
VAL_START_DATE = "2012-11-06"
VAL_END_DATE = "2012-12-03"

# Physical denormalization scales from UCI Bike Sharing Readme.txt
TEMP_SCALE_C = 41.0
ATEMP_SCALE_C = 50.0
HUM_SCALE_PCT = 100.0
WIND_SCALE_KMH = 67.0

# Random seed for reproducible day-ahead weather forecast simulation and model training
RANDOM_SEED = 42

WEATHER_LABELS = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Rain or Snow",
    4: "Heavy Rain / Snow / Fog",
}

WEEKDAY_NAMES = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}

SEASON_NAMES = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter",
}
