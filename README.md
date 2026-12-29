# Fake Job Scam Detector — ML + Explainable Signals

Project by **Ganne Aravind** to protect Indian freshers from fake job scams. Paste a job post and get a risk score with explainable signals: upfront fee/deposit, unrealistic pay, WhatsApp-only contact, urgency, no-interview/guaranteed placement, early Aadhaar/bank/OTP requests, and bond penalties — balanced against legit signals like official interview process and company-domain email.

## How it works
- **ML:** TF-IDF (1–2 grams) + Logistic Regression text classifier
- **Explainability:** regex risk/legit signal detection shown to the user
- **Risk score:** 0–100 combining model probability + signal count (LOW/MEDIUM/HIGH)
- **App:** Streamlit demo

![Confusion Matrix](reports/confusion_matrix.png)

## Honest limitation
Training data is a synthetic template dataset (400 examples) for demonstration, so test accuracy/ROC-AUC of 1.0 reflects template separability, not real-world performance. Next step: train/validate on real labelled job posts (e.g. EMSCAD dataset) before production use.

## Run
```bash
pip install -r requirements.txt
python src/train.py
pytest -q
streamlit run app.py
```

## Why this project
Freshers in India regularly face fee/deposit job scams. This combines NLP, ML classification, explainable AI, and a real social problem — not a tutorial clone.

**Safety rule: never pay a fee or deposit to get a job. Always verify on the official company careers page.**
