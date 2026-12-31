from pathlib import Path
import pandas as pd

caminho = Path(__file__).resolve().parent / "creditcard.csv"
df = pd.read_csv(caminho)

#print(df.shape)
#print(df.head())

#print(df["Class"].value_counts(normalize=True))
import numpy as np
df["Amount_log"] = np.log(df["Amount"] + 1)
print(df["Amount_log"].describe())

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
print(df["Amount_scaled"].describe())

from sklearn.model_selection import train_test_split

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.3, random_state=42
)

print("Treino:", X_train.shape, "Teste:", X_test.shape)
print("Proporção fraude treino:", y_train.mean(), "teste:", y_test.mean())

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred, digits=4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_proba), 4))

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

y_probs = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_probs)

print("AUC:", roc_auc_score(y_test, y_probs))

plt.plot(fpr, tpr)
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

from sklearn.metrics import average_precision_score, precision_recall_curve
import matplotlib.pyplot as plt

precision, recall, _ = precision_recall_curve(y_test, y_probs)
ap = average_precision_score(y_test, y_probs)
print("PR-AUC (AP):", round(ap, 4))

plt.plot(recall, precision)
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()

fraudes = df[df["Class"] == 1]
normais = df[df["Class"] == 0].sample(len(fraudes), random_state=42)

df_under = (
    pd.concat([fraudes, normais])
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)

print(df_under["Class"].value_counts())

from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)

print("Antes:", y_train.value_counts().to_dict())
print("Depois:", y_res.value_counts().to_dict())

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_probs_rf = rf.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred_rf, digits=4))
print("ROC-AUC (RF):", round(roc_auc_score(y_test, y_probs_rf), 4))

import matplotlib.pyplot as plt

importancias = rf.feature_importances_
nomes = X_train.columns

plt.figure(figsize=(10, 4))
plt.bar(range(len(importancias)), importancias)
plt.xticks(range(len(nomes)), nomes, rotation=90)
plt.title("Importância das variáveis (Random Forest)")
plt.tight_layout()
plt.show()

import shap
from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    eval_metric="logloss",
    n_jobs=-1,
    random_state=42,
)
xgb.fit(X_train, y_train)

explainer = shap.Explainer(xgb)
shap_values = explainer(X_test[:100])
shap.plots.bar(shap_values)