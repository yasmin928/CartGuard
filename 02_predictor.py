import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, confusion_matrix

SEED = 42                      # fixed seed -> reproducible results
os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/kc1.csv")
X = df.drop(columns="defects")
y = df["defects"].astype(bool)

# 70% train / 30% test, same defect share in both
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)

# Model A: simple rule
pred_rule = X_te["v(g)"] > 10

# Model B: logistic regression
model = make_pipeline(StandardScaler(),
                      LogisticRegression(class_weight="balanced", max_iter=1000))
model.fit(X_tr, y_tr)
pred_lr = model.predict(X_te).astype(bool)

rows = []
for name, pred in [("Rule v(g)>10", pred_rule), ("Logistic regression", pred_lr)]:
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    assert tn + fp + fn + tp == len(y_te)          # self-check 1
    rows.append({
        "model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": round(precision_score(y_te, pred), 3),
        "recall": round(recall_score(y_te, pred), 3),
        "flagged_share": round(pred.mean(), 3),
    })

res = pd.DataFrame(rows)
res.to_csv("results/predictor_results.csv", index=False)
print(res.to_string(index=False))
print("\nSelf-check passed: TP+FP+FN+TN equals test size =", len(y_te))
print("Real defective modules in test set:", int(y_te.sum()))