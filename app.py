import joblib, streamlit as st
from src.detector import explain, risk_level
model = joblib.load("reports/model.joblib")
st.title("Fake Job Scam Detector")
st.caption("Paste a job post. Educational tool — always verify on the official company careers page. Never pay a fee for a job.")
text = st.text_area("Job post text", height=220)
if st.button("Check risk") and text.strip():
    prob = float(model.predict_proba([text])[0][1]); risks, legit = explain(text)
    score, level = risk_level(prob, risks)
    st.metric("Risk score", f"{score}/100", level)
    st.write("Risk signals:", risks or "None detected")
    st.write("Legit signals:", legit or "None detected")
    if level=="HIGH": st.error("High risk: do not pay any fee/deposit. Verify company officially.")
