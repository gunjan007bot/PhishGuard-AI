
# PhishGuard AI
### AI-Based Email Spam and Potential Phishing Detection System

PhishGuard AI is an educational cybersecurity project that uses machine learning to classify email text as either legitimate-labelled or phishing/spam-labelled.

The application combines Natural Language Processing (NLP), machine learning and a Streamlit web interface to provide an initial assessment of suspicious email content.

## Project Overview

Phishing emails are commonly used in social engineering attacks to trick users into revealing sensitive information or interacting with malicious content.

PhishGuard AI demonstrates how a supervised machine learning model can analyse email text and provide a classification result.

## Key Features

- Email text analysis through a web interface.
- Binary classification of email text.
- TF-IDF feature extraction.
- Logistic Regression classification.
- Phishing-class and legitimate-class scores.
- Basic rule-based textual security indicators.
- Local analysis history using SQLite.
- CSV export of analysis history.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| pandas | Dataset processing |
| scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification |
| Streamlit | Web interface |
| SQLite | Analysis history |
| joblib | Model serialization |

## How It Works

1. The user enters email text.
2. The text is processed using the saved TF-IDF and Logistic Regression pipeline.
3. The application generates a classification result.
4. Separate text-pattern checks identify selected indicators.
5. The application displays the result and class scores.
6. Analysis history can be reviewed and exported.

## Model Evaluation

Reported results on the project's held-out test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 98.92% |
| ROC-AUC | 0.9993 |
| Precision (class 1) | 98.71% |
| Recall (class 1) | 99.23% |

These are dataset-specific evaluation results, not guaranteed real-world phishing detection rates.

## Individual Contribution

**Gunjan Rajput**

- Application-level testing using representative suspicious and legitimate email examples.
- Observation of classification outputs and displayed model scores.

**Academic Project Team:** Gunjan Rajput and Aryan Shakuniya.

## Project Limitations

- Analyses email text only.
- Does not verify sender identity or email authentication.
- Does not inspect attachments.
- Does not check URL reputation.
- Model scores are uncalibrated.
- Dataset labels may include broader spam or marketing messages.

This is an educational prototype, not a production email security solution.

## Future Improvements

- URL reputation analysis.
- SPF, DKIM and DMARC checks.
- Email-header analysis.
- Attachment inspection through safe scanning workflows.
- Independent external dataset evaluation.
- Model-score calibration.

## Dataset

Phishing Email Dataset by Naser Abdullah Alam, available through Kaggle.

## Project Information

- Project: PhishGuard AI
- Domain: Cybersecurity / Machine Learning
- Institution: Shreyarth University
- Programme: B.Sc. Cyber Security
- Academic Year: 2026–27

---

**Developed as an academic cybersecurity project.**


## Application Screenshots

### 1. Main Dashboard
![PhishGuard AI Dashboard](screenshots/01-phishguard-dashboard.webp)

### 2. Potential Phishing Detection
![Phishing Detection Result](screenshots/02-phishing-result.webp)

### 3. Legitimate Email Detection
![Legitimate Email Result](screenshots/03-legitimate-result.webp)

### 4. Analysis History
![Analysis History](screenshots/04-analysis-history.webp)


## Installation and Setup

### Prerequisites
- Python installed
- Git installed
- A local copy of the project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/PhishGuard-AI.git
cd PhishGuard-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Place the permitted phishing email dataset at:

`data/raw/phishing_email.csv`

The dataset is not included in this public repository.

### 5. Train the Model

```bash
python src/train_model.py
```

The trained model should be generated at:

`models/phishguard_model.pkl`

### 6. Run PhishGuard AI

```bash
streamlit run app.py
```

### 7. Run Model Evaluation

```bash
python src/evaluate_model.py
```

Evaluation outputs are generated inside the `reports/` directory.

## Important Limitations

- The application analyses email text only.
- It does not validate sender identity or email authentication.
- It does not inspect attachments or verify URL reputation.
- Displayed model scores are uncalibrated.
- Dataset evaluation results do not guarantee real-world detection performance.

This project is an educational cybersecurity prototype, not a production email security solution.
