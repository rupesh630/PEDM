# Phishing Email Detection Model

A Scikit-learn machine learning project that trains on phishing and legitimate emails, extracts textual and URL features, classifies emails as **"Phishing"** or **"Safe"**, and displays accuracy and a confusion matrix.

## Project Structure

```text
Phishing Email Detection Model/
├── data/               # Email dataset (CSV)
├── models/             # Saved Scikit-learn pipeline (.joblib)
├── outputs/            # Evaluation plots (confusion_matrix.png)
├── src/                # Source modules (features, train, predict)
├── tests/              # Automated tests
├── requirements.txt
└── README.md
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

1. **Train and evaluate the model:**
   ```powershell
   python -m src.train
   ```
2. **Classify an email:**
   ```powershell
   python -m src.predict --text "URGENT: Verify your account at http://192.168.1.10/login now!"
   ```
   Or run interactively:
   ```powershell
   python -m src.predict
   ```
3. **Run tests:**
   ```powershell
   pytest
   ```
