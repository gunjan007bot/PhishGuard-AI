
# PhishGuard AI — System Architecture

## Overview
PhishGuard AI is a local email-text classification prototype.

## Main Components

1. app.py — Streamlit user interface and model inference.
2. database.py — SQLite analysis-history management.
3. src/train_model.py — Dataset preprocessing and model training.
4. src/evaluate_model.py — Model evaluation and reporting.
5. models/ — Locally stored trained model.
6. data/raw/ — Locally stored dataset.
7. reports/ — Evaluation outputs.
8. screenshots/ — Application evidence.

## Processing Workflow

User email text
    ↓
Streamlit application
    ↓
TF-IDF transformation
    ↓
Logistic Regression classifier
    ↓
Classification and textual indicators
    ↓
SQLite analysis history

## Important Limitations

The current prototype analyses email text only.
It does not validate sender identity, inspect attachments,
or independently verify URL reputation.
