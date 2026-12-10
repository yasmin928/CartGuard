import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SEED = 42
REVIEW_COST = 200    # illustrative: cost to review/test one flagged module
FIX_TEST = 150       # from assumption register
ESCAPE_COST = 1500   # illustrative: post-release fix = 10x (excl. lost revenue)

df = pd.read_csv("data/kc1.csv")
X = df.drop(columns="defects")
y = df["defects"].astype(bool)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

rows = []
for t in np.arange(0.05, 0.80, 0.05):
    pred = p >= t
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    cost = pred.sum() * REVIEW_COST + tp * FIX_TEST + fn * ESCAPE_COST
    rows.append({"threshold": round(t, 2), "flagged": int(pred.sum()),
                 "TP": tp, "FP": fp, "FN": fn,
                 "precision": round(tp / max(tp + fp, 1), 3),
                 "recall": round(tp / (tp + fn), 3),
                 "total_cost": int(cost)})

res = pd.DataFrame(rows)
res.to_csv("results/threshold_sweep.csv", index=False)
print(res.to_string(index=False))

best = res.loc[res["total_cost"].idxmin()]
print("\nCheapest threshold:", best["threshold"], "| cost:", int(best["total_cost"]))
print("Cost if nothing is tested:", int(y.sum() * ESCAPE_COST))