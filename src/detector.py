"""Fake job scam detector: TF-IDF + Logistic Regression with explainable risk signals."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

SIGNALS = {
 "upfront_fee": r"(registration fee|security deposit|pay.{0,20}(fee|deposit|amount)|training fee|kit fee|refundable deposit)",
 "unrealistic_pay": r"(earn.{0,15}(₹|rs\.?|inr)?\s?[5-9]\d,?000.{0,20}(day|daily|week)|₹\s?\d+\s?lakh.{0,15}month|no experience.{0,30}high salary)",
 "whatsapp_only": r"(whatsapp.{0,20}(only|me|us|number)|contact.{0,15}whatsapp|telegram)",
 "urgency": r"(urgent hiring|limited seats|apply immediately|today only|hurry|last chance)",
 "no_interview": r"(no interview|direct joining|guaranteed job|100% placement|guaranteed placement)",
 "personal_docs_early": r"(aadhaar.{0,20}(before|first|send)|pan card.{0,15}send|bank details.{0,15}send|otp)",
 "bond_penalty": r"(bond.{0,20}(penalty|amount|pay)|service agreement.{0,20}penalty)",
 "vague_company": r"(reputed company|leading mnc|top company).{0,40}(name not|confidential)",
}
LEGIT_SIGNALS = {
 "official_process": r"(interview process|technical round|hr round|assessment)",
 "clear_role": r"(responsibilities|requirements|qualifications|experience required)",
 "company_domain": r"@[a-z0-9-]+\.(com|in|io|co)\b",
 "no_fee": r"(no fee|never ask.{0,20}money|free of cost)",
}

def explain(text):
    t = text.lower()
    risks = [k for k, p in SIGNALS.items() if re.search(p, t)]
    legit = [k for k, p in LEGIT_SIGNALS.items() if re.search(p, t)]
    return risks, legit

def build_model():
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)), ("clf", LogisticRegression(max_iter=1000))])

def risk_level(prob, risks):
    score = min(100, round(prob*70 + len(risks)*8))
    return score, ("HIGH" if score>=65 else "MEDIUM" if score>=40 else "LOW")
