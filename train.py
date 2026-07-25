import os
import re
import logging
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Configure simple logging to file and console
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/app.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("train")

def clean_headline(text):
    """
    Cleans a news headline by removing metadata bracket markers,
    parentheses, common sensationalist prefixes, and extra whitespace.
    """
    if not isinstance(text, str):
        return ""
    # Remove text in brackets like [VIDEO], [PHOTOS], [WATCH], [BREAKING]
    text = re.sub(r'\[.*?\]', '', text)
    # Remove text in parentheses like (IMAGES)
    text = re.sub(r'\(.*?\)', '', text)
    # Remove common prefixes like WATCH:, VIDEO:, PHOTOS:, BREAKING:
    text = re.sub(
        r'(WATCH|VIDEO|PHOTOS|BREAKING|UPDATE|ALERT|JUST IN|COURT DOCUMENT|PDF):\s*',
        '',
        text,
        flags=re.IGNORECASE
    )
    # Replace multiple spaces with a single space and strip whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def train_model():
    logger.info("Starting model training pipeline...")

    # Load datasets
    fake_path = "data/Fake.csv"
    real_path = "data/True.csv"
    
    if not os.path.exists(fake_path) or not os.path.exists(real_path):
        err = "Dataset files missing! Please ensure data/Fake.csv and data/True.csv are present."
        logger.error(err)
        raise FileNotFoundError(err)

    logger.info("Loading dataset CSV files...")
    fake = pd.read_csv(fake_path)
    real = pd.read_csv(real_path)

    # Add labels
    fake["label"] = "FAKE"
    real["label"] = "REAL"

    # Combine datasets
    data = pd.concat([fake, real])
    logger.info(f"Loaded original dataset: {len(data)} rows.")

    # High Issue Fix: Deduplicate headlines to prevent train/test data leakage
    data = data.drop_duplicates(subset=["title"])
    logger.info(f"Deduplicated dataset: {len(data)} rows (Removed duplicates).")

    # High Issue Fix: Preprocess headlines to remove bracket styling bias
    logger.info("Cleaning headlines to remove metadata markers...")
    data["title"] = data["title"].apply(clean_headline)

    # Filter out empty headlines
    data = data[data["title"].str.strip() != ""]

    # Shuffle data
    data = data.sample(frac=1, random_state=42)

    # Features and labels
    X = data["title"]
    y = data["label"]

    # Split data (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Convert text to numbers using TF-IDF
    logger.info("Vectorizing headlines using TF-IDF...")
    vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    # Medium Issue Fix: Replace deprecated PassiveAggressiveClassifier with equivalent SGDClassifier
    logger.info("Initializing SGDClassifier model...")
    model = SGDClassifier(
        loss="hinge",
        penalty=None,
        max_iter=1000,
        tol=1e-3,
        random_state=42
    )

    # Medium Issue Fix: 5-Fold Cross Validation
    logger.info("Running 5-fold cross-validation on training set...")
    cv_scores = cross_val_score(model, X_train_vectorized, y_train, cv=5, scoring="accuracy")
    logger.info(f"Cross-Validation Accuracies: {cv_scores.tolist()}")
    logger.info(f"Mean CV Accuracy: {cv_scores.mean():.4f}")

    # Train model on full training set
    logger.info("Fitting SGDClassifier model...")
    model.fit(X_train_vectorized, y_train)

    # Predict on test set
    predictions = model.predict(X_test_vectorized)

    # Accuracy
    accuracy = accuracy_score(y_test, predictions)
    logger.info(f"Test Accuracy: {accuracy:.4f}")

    # Report details
    logger.info("\nClassification Report:\n" + classification_report(y_test, predictions))
    logger.info(f"Confusion Matrix:\n{confusion_matrix(y_test, predictions)}")

    # Save model and vectorizer
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/fake_news_model.pkl")
    joblib.dump(vectorizer, "models/vectorizer.pkl")
    logger.info("Model and vectorizer saved successfully!")

if __name__ == "__main__":
    train_model()