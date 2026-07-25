import os
import re
import time
import logging
import streamlit as st
import joblib

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Configure simple logging to file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/app.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("app")

# ==========================
# PAGE SETTINGS
# ==========================

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ==========================
# LOAD MODEL (Global Error Handling)
# ==========================

model_path = "models/fake_news_model.pkl"
vectorizer_path = "models/vectorizer.pkl"

try:
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
except Exception as e:
    st.error("🚨 **System Error**: Model files could not be loaded.")
    st.warning("Please run the training pipeline first to generate the model: `python train.py`")
    st.stop()

# ==========================
# TEXT CLEANING HELPER
# ==========================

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

# ==========================
# TITLE
# ==========================

st.title("📰 Fake News Detector")

st.markdown(
    """
    Detect whether a news headline is **REAL** or **FAKE**
    using Machine Learning and NLP.
    """
)

st.divider()

# ==========================
# INPUT
# ==========================

news_text = st.text_area(
    "Enter News Headline",
    placeholder="Example: Government announces new education policy",
    height=150
)

# ==========================
# BUTTON
# ==========================

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    predict_btn = st.button(
        "🔍 Detect News",
        use_container_width=True
    )

# ==========================
# PREDICTION (With Validation and Logging)
# ==========================

if predict_btn:
    start_time = time.time()

    # 1. Input Validation: Check empty input
    if news_text.strip() == "":
        st.warning("⚠️ Please enter a news headline.")
        st.stop()

    # 2. Input Validation: Limit extremely large inputs (DoS prevention)
    if len(news_text) > 500:
        st.error("⚠️ Security Warning: Input headline is too long (maximum 500 characters).")
        st.stop()

    # 3. Input Validation: Reject random gibberish (less than 3 words)
    word_count = len(news_text.split())
    if word_count < 3:
        st.warning("⚠️ Please enter a meaningful news headline (at least 3 words).")
        st.stop()

    # High Issue Fix: Clean input before passing it to vectorizer
    cleaned_headline = clean_headline(news_text)
    
    if cleaned_headline == "":
        st.warning("⚠️ Input contains only symbols or tags. Please enter a valid news headline.")
        st.stop()

    # Show entered text
    st.subheader("📝 Entered Headline")
    st.info(news_text)

    # Convert text using vectorizer
    news_vector = vectorizer.transform([cleaned_headline])

    # Predict
    prediction = model.predict(news_vector)

    # Confidence calculation
    score = model.decision_function(news_vector)
    confidence = abs(score[0])
    confidence_percent = min(confidence * 20, 100)

    # Medium Issue Fix: Structured Logging (Privacy Preserving - no raw text)
    duration = time.time() - start_time
    logger.info(
        f"Prediction: {prediction[0]} | Confidence: {confidence_percent:.1f}% | "
        f"Length: {len(news_text)} chars | Words: {word_count} | Duration: {duration:.4f}s"
    )

    st.divider()

    st.subheader("📊 Prediction Result")

    if prediction[0] == "FAKE":
        st.error("🚨 FAKE NEWS DETECTED")
        st.progress(confidence_percent / 100)
    else:
        st.success("✅ REAL NEWS DETECTED")
        st.progress(confidence_percent / 100)

    st.metric(
        label="Confidence",
        value=f"{confidence_percent:.1f}%"
    )

# ==========================
# SIDEBAR
# ==========================

with st.sidebar:
    st.header("📌 About")
    st.write(
        """
        This project uses:

        - TF-IDF Vectorization
        - SGD Classifier (Support Vector Machine equivalent)
        - Scikit-learn
        - Streamlit
        """
    )

    st.divider()

    st.metric(
        "Dataset Size",
        "38,729"
    )

    st.metric(
        "Model",
        "SGD Classifier"
    )

    st.metric(
        "Task",
        "Fake News Detection"
    )

# ==========================
# FOOTER
# ==========================

st.divider()

st.caption(
    "Built using Scikit-learn, TF-IDF Vectorization and Streamlit."
)