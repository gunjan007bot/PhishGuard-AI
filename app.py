
import re
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path
from datetime import datetime

from database import (
    initialize_database,
    save_analysis,
    get_history,
    clear_history
)

# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "phishguard_model.pkl"

# Initialize SQLite database
initialize_database()

# ==========================================
# 2. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>
:root {
    --pg-bg: #07111f;
    --pg-panel: #0d1b2a;
    --pg-panel-2: #102338;
    --pg-border: rgba(148, 163, 184, 0.18);
    --pg-text: #e5edf7;
    --pg-muted: #91a4ba;
    --pg-accent: #38bdf8;
    --pg-teal: #2dd4bf;
}

/* App canvas and content width */
.stApp {
    background:
        radial-gradient(ellipse at 12% 0%, rgba(14, 116, 144, 0.18), transparent 34%),
        linear-gradient(145deg, #07111f 0%, #0a1625 55%, #081321 100%);
    color: var(--pg-text);
}
.block-container {
    max-width: 1320px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */
.main-title {
    font-size: clamp(2.1rem, 4vw, 3.15rem);
    line-height: 1.12;
    font-weight: 850;
    letter-spacing: -0.045em;
    text-align: center;
    color: #f1f7ff;
    margin: 0.25rem 0 0.35rem;
}
.subtitle {
    text-align: center;
    color: #9fb3c8;
    font-size: 1rem;
    letter-spacing: 0.035em;
    margin: 0 auto 1.5rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1b2b 0%, #091522 100%);
    border-right: 1px solid var(--pg-border);
}
section[data-testid="stSidebar"] * {
    color: #dce8f5;
}

/* Headings and body copy */
h1, h2, h3, h4 {
    color: #edf5ff !important;
    letter-spacing: -0.02em;
}
p, label, .stCaption, [data-testid="stMarkdownContainer"] {
    color: #d2deeb;
}
[data-testid="stCaptionContainer"] {
    color: var(--pg-muted);
}

/* Metrics and bordered panels */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(16, 35, 56, 0.96), rgba(11, 27, 43, 0.96));
    border: 1px solid var(--pg-border);
    border-radius: 16px;
    padding: 17px 18px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.16);
}
div[data-testid="stMetricLabel"] {
    color: #9fb3c8 !important;
}
div[data-testid="stMetricValue"] {
    color: #f3f8ff !important;
    font-weight: 750;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--pg-border) !important;
    border-radius: 16px !important;
}

/* Inputs */
.stTextArea textarea, .stTextInput input {
    background: #0b1b2b !important;
    color: #e8f1fb !important;
    border: 1px solid rgba(125, 163, 195, 0.32) !important;
    border-radius: 12px !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--pg-accent) !important;
    box-shadow: 0 0 0 1px var(--pg-accent) !important;
}
[data-testid="stFileUploader"] {
    background: rgba(13, 27, 42, 0.65);
    border: 1px dashed rgba(125, 163, 195, 0.38);
    border-radius: 14px;
}

/* Buttons */
div.stButton > button, div.stDownloadButton > button {
    min-height: 44px;
    border-radius: 11px;
    border: 1px solid rgba(56, 189, 248, 0.42);
    font-weight: 700;
    transition: all 140ms ease-in-out;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #0891b2, #0d9488);
    color: #ffffff;
    border: 0;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    border-color: #38bdf8;
    color: #ffffff;
    transform: translateY(-1px);
}

/* Tables, alerts, separators */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--pg-border);
    border-radius: 12px;
    overflow: hidden;
}
div[data-testid="stAlert"] {
    border-radius: 12px;
    border-width: 1px;
}
hr {
    border-color: var(--pg-border) !important;
}

/* Progress indicators and links */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #0891b2, #2dd4bf);
}
a {
    color: #67d7f5 !important;
}

/* Keep the layout usable on smaller screens */
@media (max-width: 768px) {
    .block-container {
        padding: 1.2rem 1rem 2rem;
    }
    .main-title {
        font-size: 2rem;
    }
    .subtitle {
        font-size: 0.88rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

    model_classes = list(
        model.named_steps["classifier"].classes_
    )

    if 0 not in model_classes or 1 not in model_classes:
        raise ValueError("Expected model classes 0 and 1.")

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# 4. SESSION STATE
# ==========================================

if "email_text" not in st.session_state:
    st.session_state.email_text = ""

if "last_result" not in st.session_state:
    st.session_state.last_result = None


def clear_input():
    st.session_state.email_text = ""
    st.session_state.last_result = None


# ==========================================
# 5. TEXTUAL SECURITY INDICATORS
# ==========================================

def find_indicators(email):

    patterns = {
        "Urgent or threatening language":
            r"\b(urgent|immediately|act now|suspended|"
            r"suspension|expire|final warning)\b",

        "Sensitive information request":
            r"\b(password|credentials|passcode|otp|pin|"
            r"verify your account|confirm your credentials)\b",

        "Web link present":
            r"https?://[^\s<>]+|www\.[^\s<>]+"
    }

    indicators = []

    for description, pattern in patterns.items():

        if re.search(pattern, email, re.IGNORECASE):
            indicators.append(description)

    return indicators


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🛡️ PhishGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Phishing Email Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🛡️ PhishGuard AI")

    st.caption("CYBERSECURITY ANALYSIS PLATFORM")

    st.divider()

    st.subheader("System Information")

    st.write("**Machine Learning:**")
    st.write("TF-IDF + Logistic Regression")

    st.write("**Application:**")
    st.write("Python + Streamlit")

    st.write("**Execution:**")
    st.write("Local application")

    st.divider()

    st.subheader("Detection Categories")

    st.success("Legitimate classification")

    st.error("Potential phishing classification")

    st.divider()

    st.subheader("Security Notice")

    st.caption(
        "This is an educational detection prototype. "
        "A legitimate classification does not guarantee "
        "that an email is safe."
    )



# ==========================================
# 8. DASHBOARD METRICS
# ==========================================

history_records = get_history()

total_analyses = len(history_records)

phishing_count = sum(
    item["Classification"] == "Potential Phishing"
    for item in history_records
)

legitimate_count = sum(
    item["Classification"] == "Likely Legitimate"
    for item in history_records
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Analyses", total_analyses)

with col2:
    st.metric("Phishing Flags", phishing_count)

with col3:
    st.metric("Likely Legitimate", legitimate_count)

st.divider()


# ==========================================
# 9. EMAIL ANALYZER
# ==========================================

st.header("📧 Email Security Analyzer")

st.write(
    "Enter the email content below. "
    "PhishGuard AI will analyze it using the trained model."
)

email_text = st.text_area(
    "Email Content",
    height=230,
    max_chars=20000,
    placeholder=(
        "Dear Customer,\n\n"
        "Your account requires verification...\n\n"
        "Paste your email content here."
    ),
    key="email_text"
)


col1, col2 = st.columns(2)

with col1:

    analyze = st.button(
        "🔍 Analyze Email",
        type="primary",
        width="stretch"
    )

with col2:

    st.button(
        "🗑️ Clear",
        on_click=clear_input,
        width="stretch"
    )



# ==========================================
# 10. CLASSIFICATION
# ==========================================

if analyze:

    email = st.session_state.email_text.strip()

    if len(email) < 20:

        st.warning(
            "Please enter an email containing at least 20 characters."
        )

    else:

            with st.spinner ("Analyzing email content..."):

             prediction = int(
                model.predict([email])[0]
            )

            probabilities = model.predict_proba([email])[0]

            phishing_index = model_classes.index(1)
            legitimate_index = model_classes.index(0)

            phishing_score = (
               float(probabilities[phishing_index]) * 100
)

            legitimate_score = (
              float(probabilities[legitimate_index]) * 100
            )

            indicators = find_indicators(email)

            classification = (
                "Potential Phishing"
                if prediction == 1
                else "Likely Legitimate"
            )

            result = {
                "prediction": prediction,
                "score": phishing_score,
                "legitimate_score": legitimate_score,
                "indicators": indicators,
                "classification": classification
            }

            st.session_state.last_result = result

            save_analysis(
                classification,
                phishing_score,
                indicators
            )

            st.rerun()
                    


# ==========================================
# 11. DISPLAY ANALYSIS RESULTS
# ==========================================

result = st.session_state.last_result

if result is not None:

    st.divider()

    st.header("📊 Analysis Results")

    result_col, score_col, legitimate_col = st.columns([2, 1, 1])

    with result_col:

        if result["prediction"] == 1:

            st.error(
                "⚠️ Potential Phishing Email Detected"
            )

            st.write(
                "The model classified this message "
                "as belonging to the phishing-labeled class."
            )

        else:

            st.success(
                "✅ Likely Legitimate Email"
            )

            st.write(
                "The model classified this message "
                "as belonging to the legitimate-labeled class."
            )

        with score_col:

             st.metric(
                "Phishing-class score",
                f"{result['score']:.2f}%"
            )

        with legitimate_col:

             st.metric(
                "Legitimate-class score",
                 f"{result['legitimate_score']:.2f}%"
            )

    st.caption(
        "This is an uncalibrated model score, "
        "not a verified probability of malicious activity."
    )

    st.progress(result["score"] / 100)

    st.subheader("🔎 Textual Security Indicators")

    if result["indicators"]:

        for indicator in result["indicators"]:

            st.warning(f"⚠️ {indicator}")

    else:

        st.info(
            "No indicators from the basic text rules were found."
        )

    st.caption(
        "These indicators are simple text-pattern checks. "
        "They do not independently establish whether an email is malicious."
    )



# ==========================================
# 12. ANALYSIS HISTORY
# ==========================================

st.divider()

st.header("📁 Analysis History")

history_records = get_history()

if history_records:

    history_df = pd.DataFrame(history_records)

    st.dataframe(
        history_df,
        width="stretch",
        hide_index=True
    )

    csv_data = history_df.to_csv(index=False)

    st.download_button(
        label="⬇️ Download Analysis History (CSV)",
        data=csv_data,
        file_name="phishguard_analysis_history.csv",
        mime="text/csv",
        width="stretch"
    )

    if st.button("Clear Analysis History"):

        clear_history()

        st.session_state.last_result = None

        st.rerun()

else:

    st.info(
        "No analysis history available. "
        "Analyze an email to create your first record."
    )



# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "PHISHGUARD AI | EDUCATIONAL CYBERSECURITY PROJECT"
)

st.caption(
    "This prototype analyzes email text using a locally "
    "loaded machine-learning model. It does not verify sender "
    "identity, inspect URL reputation, analyze attachments, "
    "or guarantee protection against phishing."
)

st.caption(
   "Analysis history is stored locally in an SQLite database. "
   "Original email message contents are not saved."
)
