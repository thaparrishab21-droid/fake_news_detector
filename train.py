import os
import json
import time
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# Import custom modules
import config
from utils import clean_headline, setup_logger

# Initialize logger
logger = setup_logger("train_pipeline", config.LOG_PATH)

def run_training_pipeline():
    logger.info("Initializing ML training pipeline...")
    start_time = time.time()
    
    # 1. Load datasets
    if not os.path.exists(config.FAKE_DATA_PATH) or not os.path.exists(config.TRUE_DATA_PATH):
        err_msg = f"Dataset files not found. Ensure they exist at data/Fake.csv and data/True.csv."
        logger.error(err_msg)
        raise FileNotFoundError(err_msg)
        
    logger.info("Loading dataset CSV files...")
    fake = pd.read_csv(config.FAKE_DATA_PATH)
    real = pd.read_csv(config.TRUE_DATA_PATH)
    
    logger.info(f"Loaded fake dataset: {fake.shape[0]} rows, real dataset: {real.shape[0]} rows.")
    
    # Add labels
    fake["label"] = "FAKE"
    real["label"] = "REAL"
    
    # Combine datasets
    data = pd.concat([fake, real])
    original_size = len(data)
    
    # 2. Drop duplicate titles to prevent data leakage
    data = data.drop_duplicates(subset=["title"])
    deduped_size = len(data)
    logger.info(
        f"Data deduplication: Removed {original_size - deduped_size} duplicate titles. "
        f"New dataset size: {deduped_size} rows."
    )
    
    # 3. Clean headlines
    logger.info("Preprocessing headlines (removing bracket metadata and special tags)...")
    data["cleaned_title"] = data["title"].apply(clean_headline)
    
    # Remove any empty titles that resulted from cleaning
    data = data[data["cleaned_title"].str.strip() != ""]
    cleaned_size = len(data)
    if deduped_size - cleaned_size > 0:
        logger.info(f"Removed {deduped_size - cleaned_size} empty headlines after preprocessing.")

    # Shuffle data
    data = data.sample(frac=1, random_state=42)
    
    # Features and labels
    X = data["cleaned_title"]
    y = data["label"]
    
    # 4. Split data
    logger.info("Splitting dataset into 80/20 train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
    
    # 5. Convert text to numbers using TF-IDF
    logger.info("Vectorizing text using TF-IDF (removing English stop words, max features = 10000)...")
    vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    # 6. Create model
    # SGDClassifier with loss='hinge' is mathematically equivalent to Passive Aggressive I classifier,
    # but does not raise deprecation warnings.
    logger.info("Initializing SGDClassifier model (loss='hinge', penalty=None)...")
    model = SGDClassifier(
        loss="hinge",
        penalty=None,
        max_iter=1000,
        tol=1e-3,
        random_state=42
    )
    
    # 7. Cross-Validation on the training set
    logger.info("Running 5-fold cross-validation on training data to verify generalization...")
    cv_scores = cross_val_score(model, X_train_vectorized, y_train, cv=5, scoring="accuracy")
    logger.info(f"Cross-Validation Accuracies: {cv_scores.tolist()}")
    logger.info(f"Mean CV Accuracy: {cv_scores.mean():.4f}")
    
    # 8. Train model on full training set
    logger.info("Fitting SGDClassifier on full training dataset...")
    model.fit(X_train_vectorized, y_train)
    
    # 9. Evaluate
    logger.info("Evaluating model performance on test set...")
    train_preds = model.predict(X_train_vectorized)
    test_preds = model.predict(X_test_vectorized)
    
    train_acc = accuracy_score(y_train, train_preds)
    test_acc = accuracy_score(y_test, test_preds)
    
    logger.info(f"Final Train Accuracy: {train_acc:.4f}")
    logger.info(f"Final Test Accuracy: {test_acc:.4f}")
    
    # Generate classification report and confusion matrix
    report_dict = classification_report(y_test, test_preds, output_dict=True)
    conf_matrix = confusion_matrix(y_test, test_preds).tolist()
    
    logger.info("Classification Report on Test Set:")
    logger.info(classification_report(y_test, test_preds))
    logger.info(f"Confusion Matrix: {conf_matrix}")
    
    # 10. Extract Feature Importances (Explainability)
    logger.info("Extracting top feature coefficients for explainability...")
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    
    feature_coefs = list(zip(feature_names, coefs))
    
    # Since classes are ['FAKE', 'REAL'], REAL is class 1 (positive coefs), FAKE is class 0 (negative coefs)
    # Sort by coefficient values
    feature_coefs.sort(key=lambda x: x[1])
    
    top_fake_words = [{"word": word, "coef": float(coef)} for word, coef in feature_coefs[:50]]
    top_real_words = [{"word": word, "coef": float(coef)} for word, coef in feature_coefs[-50:][::-1]]
    
    explainability_data = {
        "classes": model.classes_.tolist(),
        "top_fake": top_fake_words,
        "top_real": top_real_words
    }
    
    # 11. Save model, vectorizer, and feature importances
    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    logger.info(f"Saving model to {config.MODEL_PATH}...")
    joblib.dump(model, config.MODEL_PATH)
    
    logger.info(f"Saving vectorizer to {config.VECTORIZER_PATH}...")
    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    
    logger.info(f"Saving feature importances to {config.FEATURE_IMPORTANCE_PATH}...")
    with open(config.FEATURE_IMPORTANCE_PATH, "w", encoding="utf-8") as f:
        json.dump(explainability_data, f, indent=4)
        
    duration = time.time() - start_time
    logger.info(
        f"Training pipeline completed successfully in {duration:.2f} seconds!",
        extra={"extra_data": {"duration_seconds": duration, "test_accuracy": test_acc}}
    )

if __name__ == "__main__":
    try:
        run_training_pipeline()
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}", exc_info=True)
        exit(1)