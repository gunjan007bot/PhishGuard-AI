
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "phishing_email.csv"
MODEL_PATH = BASE_DIR / "models" / "phishguard_model.pkl"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD MODEL AND DATASET
# ==========================================

print("=" * 50)
print("       PHISHGUARD AI - MODEL EVALUATION")
print("=" * 50)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset missing: {DATA_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model missing: {MODEL_PATH}")

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH)

print("Loading trained model...")
model = joblib.load(MODEL_PATH)


# ==========================================
# 3. REPEAT TRAINING PREPROCESSING
# ==========================================

df = df[["text_combined", "label"]].dropna().copy()

df["text_combined"] = (
    df["text_combined"].astype(str).str.strip()
)

df["label"] = pd.to_numeric(
    df["label"], errors="coerce"
)

df = df.dropna(subset=["label"])

df = df[
    df["text_combined"].str.len() >= 10
]

if not df["label"].isin([0, 1]).all():
    raise ValueError("Unexpected dataset labels.")

df["label"] = df["label"].astype(int)

df["text_combined"] = (
    df["text_combined"].str.slice(0, 30000)
)

df = df.drop_duplicates(
    subset=["text_combined"]
)

X = df["text_combined"]
y = df["label"]


# ==========================================
# 4. REPRODUCE THE ORIGINAL TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTest records:", len(X_test))


# ==========================================
# 5. GENERATE PREDICTIONS
# ==========================================

print("\nEvaluating model...")

predictions = model.predict(X_test)

classes = list(model.named_steps["classifier"].classes_)
positive_index = classes.index(1)

phishing_scores = model.predict_proba(X_test)[
    :, positive_index
]


# ==========================================
# 6. PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(y_test, predictions)

auc = roc_auc_score(
    y_test,
    phishing_scores
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

report = classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Legitimate", "Phishing"],
    zero_division=0
)

print("\n========== PERFORMANCE ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"ROC-AUC: {auc:.4f}")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(cm)

print("\nDetailed Error Analysis:")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print(
    f"\nPhishing Recall: {tp / (tp + fn) * 100:.2f}%"
    if tp + fn else "\nPhishing Recall: Undefined"
)


# ==========================================
# 7. SAVE CONFUSION MATRIX IMAGE
# ==========================================

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Phishing"]
)

display.plot(values_format="d")

plt.title("PhishGuard AI - Confusion Matrix")
plt.tight_layout()

chart_path = REPORT_DIR / "confusion_matrix.png"

plt.savefig(
    chart_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 8. SAVE EVALUATION REPORT
# ==========================================

report_path = REPORT_DIR / "evaluation_report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("PHISHGUARD AI - MODEL EVALUATION\n")
    file.write("=" * 40 + "\n")

    file.write(f"Test records: {len(X_test)}\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"ROC-AUC: {auc:.4f}\n")

    file.write("\nClassification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

    file.write("\n\nError Analysis:\n")
    file.write(f"True Negatives: {tn}\n")
    file.write(f"False Positives: {fp}\n")
    file.write(f"False Negatives: {fn}\n")
    file.write(f"True Positives: {tp}\n")

print("\nEvaluation completed successfully!")

print("Saved report:", report_path)
print("Saved chart:", chart_path)
