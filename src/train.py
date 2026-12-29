import json, random
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from detector import build_model

ROOT = Path(__file__).resolve().parents[1]
random.seed(42)
scam_templates = [
 "Urgent hiring data entry earn ₹80000 per month no experience pay registration fee WhatsApp only limited seats",
 "Guaranteed job direct joining no interview security deposit refundable send Aadhaar first contact WhatsApp",
 "Work from home earn ₹5000 daily training fee required hurry apply immediately telegram contact",
 "Top company confidential name 100% placement pay kit fee before joining no interview",
 "Fresher job high salary no experience bond penalty amount pay deposit WhatsApp me now",
]
legit_templates = [
 "Data Analyst Hyderabad responsibilities SQL Python Power BI requirements BTech interview process technical round HR round apply careers company.com no fee",
 "Machine Learning Intern remote qualifications Python scikit-learn assessment and interview process official email hr@company.in",
 "Software Developer fresher Hyderabad experience required 0-1 years responsibilities coding testing interview rounds no fee",
 "Business Analyst intern responsibilities Excel dashboards requirements communication interview process apply official portal",
 "Junior Data Scientist role qualifications statistics Python SQL technical assessment HR round company domain email",
]
texts, labels = [], []
for i in range(200):
    texts.append(random.choice(scam_templates) + f" opening {i}"); labels.append(1)
    texts.append(random.choice(legit_templates) + f" opening {i}"); labels.append(0)
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)
model = build_model(); model.fit(X_train, y_train)
pred, prob = model.predict(X_test), model.predict_proba(X_test)[:,1]
metrics = {"accuracy": round(float(accuracy_score(y_test,pred)),4), "roc_auc": round(float(roc_auc_score(y_test,prob)),4),
 "note": "Synthetic template dataset for demonstration; validate on real labelled job posts before production use.",
 "report": classification_report(y_test,pred,target_names=["legit","scam"],output_dict=True)}
(ROOT/"reports").mkdir(exist_ok=True)
(ROOT/"reports"/"metrics.json").write_text(json.dumps(metrics,indent=2))
joblib.dump(model, ROOT/"reports"/"model.joblib")
fig,ax=plt.subplots(); ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=["legit","scam"],ax=ax); fig.savefig(ROOT/"reports"/"confusion_matrix.png",dpi=150,bbox_inches="tight")
print(metrics["accuracy"], metrics["roc_auc"])
