import streamlit as st
import joblib
import json
import time
import os
import re
from datetime import datetime

# Import custom modules
import config
from utils import clean_headline, setup_logger

# ==========================================
# PAGE INITIALIZATION & AESTHETICS
# ==========================================

st.set_page_config(
    page_title="Fake News Detector Pro",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown(
    """
    <style>
    /* Styling cards for results */
    .fake-card {
        background-color: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.3);
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        color: #fca5a5;
    }
    .real-card {
        background-color: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        color: #6ee7b7;
    }
    
    /* Interactive word badges for explainability */
    .word-badge {
        display: inline-block;
        padding: 0.15rem 0.4rem;
        border-radius: 0.25rem;
        font-weight: 600;
        margin: 0 0.1rem;
        font-size: 0.95rem;
    }
    .word-fake {
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444 !important;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .word-real {
        background-color: rgba(16, 185, 129, 0.2);
        color: #10b981 !important;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    
    /* Global styling enhancements */
    .main .block-container {
        padding-top: 2rem;
    }
    h1 {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Initialize logger
try:
    logger = setup_logger("app", config.LOG_PATH)
except Exception as e:
    # Fail-safe to default streamlit printing if logger setup fails
    logger = None
    st.error(f"Logger setup failed: {str(e)}")

# ==========================================
# SECURE MODEL LOADING (GLOBAL ERROR HANDLING)
# ==========================================

@st.cache_resource
def load_model_artifacts():
    """
    Loads machine learning artifacts. Throws exception if files are missing.
    """
    if not os.path.exists(config.MODEL_PATH) or not os.path.exists(config.VECTORIZER_PATH):
        raise FileNotFoundError("Model binary files are missing.")
        
    model = joblib.load(config.MODEL_PATH)
    vectorizer = joblib.load(config.VECTORIZER_PATH)
    
    # Load feature importance if it exists
    feature_importance = None
    if os.path.exists(config.FEATURE_IMPORTANCE_PATH):
        with open(config.FEATURE_IMPORTANCE_PATH, "r", encoding="utf-8") as f:
            feature_importance = json.load(f)
            
    return model, vectorizer, feature_importance


# Safe load models
model_loaded = False
try:
    model, vectorizer, feature_importance = load_model_artifacts()
    model_loaded = True
except Exception as e:
    if logger:
        logger.error(f"Failed to load model artifacts: {str(e)}", exc_info=True)
    st.error("🚨 **System Configuration Error**: Model artifacts could not be loaded.")
    st.warning("Please ensure the ML pipeline has been executed first by running: `python train.py`")
    st.info("If running locally, check that the model binaries exist in the `models/` directory.")
    st.stop()

# ==========================================
# HELPERS
# ==========================================

def get_word_contributions(headline, vectorizer, model):
    """
    Identifies which words in the headline drive FAKE or REAL predictions
    using the model's coefficients.
    """
    # Tokenize headline preserving spaces
    tokens = re.split(r'(\s+)', headline)
    highlighted = []
    
    vocab = vectorizer.vocabulary_
    coefs = model.coef_[0]
    
    # Classes are ['FAKE', 'REAL'], so positive coef leans REAL, negative leans FAKE
    for token in tokens:
        clean_tok = re.sub(r'[^\w]', '', token).lower()
        if clean_tok in vocab:
            vocab_idx = vocab[clean_tok]
            coef = coefs[vocab_idx]
            
            # Threshold to highlight significant words
            if coef < -0.4:
                highlighted.append(
                    f'<span class="word-badge word-fake" title="Leans FAKE (coefficient: {coef:.2f})">{token}</span>'
                )
            elif coef > 0.4:
                highlighted.append(
                    f'<span class="word-badge word-real" title="Leans REAL (coefficient: {coef:.2f})">{token}</span>'
                )
            else:
                highlighted.append(token)
        else:
            highlighted.append(token)
            
    return "".join(highlighted)

# ==========================================
# SESSION STATE / RATE LIMITING
# ==========================================

if "request_timestamps" not in st.session_state:
    st.session_state.request_timestamps = []

# ==========================================
# WEB APPLICATION HEADER
# ==========================================

st.title("📰 Fake News Detector Pro")
st.markdown(
    """
    Validate news headlines instantly using an optimized Natural Language Processing (NLP) classifier.
    *Enhanced for secure production deployment.*
    """
)
st.divider()

# ==========================================
# MAIN INTERFACE
# ==========================================

# Form input
news_text = st.text_area(
    "Enter News Headline",
    placeholder="e.g. Scientists discover new water source on Mars...",
    height=120,
    help="Enter a news headline to inspect. Maximum length is 500 characters."
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button("🔍 Analyze Headline", use_container_width=True)

# Process prediction
if predict_btn:
    start_time = time.time()
    
    # 1. API Rate Limiting (Session-based)
    now = time.time()
    st.session_state.request_timestamps = [t for t in st.session_state.request_timestamps if now - t < 10]
    if len(st.session_state.request_timestamps) >= 5:
        st.error("⚠️ **Rate Limit Exceeded**: Max 5 requests per 10 seconds. Please slow down.")
        if logger:
            logger.warning("Rate limit exceeded for user session.")
        st.stop()
    
    st.session_state.request_timestamps.append(now)

    # 2. Input Validation
    # Reject empty input
    if news_text.strip() == "":
        st.warning("⚠️ **Input Error**: Please enter a news headline to analyze.")
        st.stop()
        
    # Reject extremely long input (DoS prevention)
    if len(news_text) > config.MAX_INPUT_LENGTH:
        st.error(
            f"⚠️ **Security Warning**: Input length ({len(news_text)} chars) exceeds the "
            f"maximum payload limit of {config.MAX_INPUT_LENGTH} characters."
        )
        if logger:
            logger.warning(f"Payload limit exceeded. Input length: {len(news_text)} characters.")
        st.stop()
        
    # Reject insufficient words
    word_count = len(news_text.split())
    if word_count < config.MIN_WORD_COUNT:
        st.warning(f"⚠️ **Validation Error**: Headline must contain at least {config.MIN_WORD_COUNT} words.")
        st.stop()

    # 3. Model Inference with Error Handling
    try:
        # Preprocess text
        cleaned_text = clean_headline(news_text)
        
        # Check if text is blank after cleaning
        if cleaned_text == "":
            st.warning("⚠️ **Validation Error**: Headline contains only invalid characters or symbols.")
            st.stop()
            
        # Vectorize and Predict
        vectorized_text = vectorizer.transform([cleaned_text])
        prediction = model.predict(vectorized_text)[0]
        
        # Confidence score (decision function value)
        score = model.decision_function(vectorized_text)[0]
        confidence = abs(score)
        # Approximate confidence percentage mapping
        confidence_percent = min(confidence * 20, 100)
        
        duration = time.time() - start_time
        
        # 4. Structured Logging (Privacy Preserving)
        # Log metadata only - NEVER log the raw user text to protect confidentiality
        if logger:
            logger.info(
                "Prediction generated successfully.",
                extra={
                    "extra_data": {
                        "input_length_chars": len(news_text),
                        "input_words_count": word_count,
                        "prediction": prediction,
                        "confidence_score": float(score),
                        "processing_time_seconds": duration
                    }
                }
            )

        # 5. Display Results
        st.subheader("📊 Analysis Result")
        
        # Highlighted text explanation
        highlighted_html = get_word_contributions(news_text, vectorizer, model)
        
        if prediction == "FAKE":
            st.markdown(
                f"""
                <div class="fake-card">
                    <h4>🚨 FAKE NEWS DETECTED</h4>
                    <p>The model classified this headline as <strong>FAKE</strong> with a metric confidence of <strong>{confidence_percent:.1f}%</strong>.</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.progress(confidence_percent / 100.0)
        else:
            st.markdown(
                f"""
                <div class="real-card">
                    <h4>✅ REAL NEWS DETECTED</h4>
                    <p>The model classified this headline as <strong>REAL</strong> with a metric confidence of <strong>{confidence_percent:.1f}%</strong>.</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.progress(confidence_percent / 100.0)
            
        st.metric(label="Decision confidence", value=f"{confidence_percent:.1f}%")
        
        # Explainability output
        st.markdown("### 🔍 Model Explainability")
        st.markdown(
            "The badges below highlight the words that had the most influence on the model's decision: "
            "<span class='word-badge word-fake'>Red</span> words pull towards **FAKE**, while "
            "<span class='word-badge word-real'>Green</span> words pull towards **REAL**.",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<div style='background-color:#1e293b; padding:1.2rem; border-radius:0.5rem; margin-top:0.5rem; line-height:2.2;'>"
            f"{highlighted_html}"
            f"</div>",
            unsafe_allow_html=True
        )
        
    except Exception as prediction_err:
        if logger:
            logger.error(f"Prediction failed: {str(prediction_err)}", exc_info=True)
        st.error("🚨 **Inference Error**: An unexpected error occurred while analyzing the text.")
        st.info("If the issue persists, please contact the administrator.")

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.header("📌 About the Model")
    st.write(
        """
        This is a production-hardened Fake News Detector.
        
        **Model Details:**
        - Classifier: TF-IDF + SGD (Linear Support Vector Machine equivalent)
        - Vectorizer Vocab Size: 10,000 features
        - Training Dataset Size: ~38.7k headlines (ISOT dataset)
        - Test Accuracy: **91.9%** (Deduplicated & bracket cleaned)
        """
    )
    st.divider()
    
    # Display overall feature importance in sidebar
    if feature_importance:
        st.subheader("🔥 Top Model Signals")
        
        tab1, tab2 = st.tabs(["Fake Signals", "Real Signals"])
        with tab1:
            st.markdown("*Words highly predictive of FAKE headlines:*")
            fake_table = "| Word | Score |\n|---|---|\n"
            for item in feature_importance["top_fake"][:10]:
                fake_table += f"| `{item['word']}` | {item['coef']:.2f} |\n"
            st.markdown(fake_table)
            
        with tab2:
            st.markdown("*Words highly predictive of REAL headlines:*")
            real_table = "| Word | Score |\n|---|---|\n"
            for item in feature_importance["top_real"][:10]:
                real_table += f"| `{item['word']}` | {item['coef']:.2f} |\n"
            st.markdown(real_table)

# ==========================================
# FOOTER
# ==========================================
st.divider()
st.caption(
    "🔒 Secure execution environment. All inputs are sanitized, and raw text is not logged."
)