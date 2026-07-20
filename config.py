import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Data file paths
FAKE_DATA_PATH = os.getenv("FAKE_DATA_PATH", os.path.join(BASE_DIR, "data", "Fake.csv"))
TRUE_DATA_PATH = os.getenv("TRUE_DATA_PATH", os.path.join(BASE_DIR, "data", "True.csv"))

# Model file paths
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(BASE_DIR, "models", "fake_news_model.pkl"))
VECTORIZER_PATH = os.getenv("VECTORIZER_PATH", os.path.join(BASE_DIR, "models", "vectorizer.pkl"))
FEATURE_IMPORTANCE_PATH = os.getenv("FEATURE_IMPORTANCE_PATH", os.path.join(BASE_DIR, "models", "feature_importance.json"))

# Logging configurations
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_PATH = os.getenv("LOG_PATH", os.path.join(LOG_DIR, "app.log"))

# Security & Validation constraints
MAX_INPUT_LENGTH = int(os.getenv("MAX_INPUT_LENGTH", "500"))  # Max chars allowed
MIN_WORD_COUNT = int(os.getenv("MIN_WORD_COUNT", "3"))        # Min words required for model to predict
PAYLOAD_SIZE_LIMIT_MB = 2                                      # Payload size limit
