"""Step 5 - Exit criteria and release-readiness score."""
import os
import pathlib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from inputs import EXIT_CRITERIA, READY_SCORE_MIN, STATE_ILLUSTRATIVE

BASE = pathlib.Path(__file__).parent
os.makedirs(BASE / "results", exist_ok=True)

# ---- measured values from the earlier real-data steps ----
weekly = pd.read_csv(BASE / "data" / "musa_sys1.csv")
last_full_week = weekly["week"].max() - 1        # week 14 holds only 1 day of data
last_week_discovery = int(weekly.loc[weekly["week"] == last_full_week, "failures"].iloc[0])

fc = pd.read_csv(BASE / "results" / "forecast_next_cycles.csv")
expected_new = float(fc.loc[fc["extra_test_weeks"] == 1, "expected_new_defects"].iloc[0])

sw = pd.read_csv(BASE / "results" / "threshold_sweep.csv")
best = sw.loc[sw["total_cost"].idxmin()]
recall = float(best["recall"])

state = {"expected_new_defects_1wk": expected_new,
         "last_week_discovery": last_week_discovery,
         "predictor_recall": recall, **STATE_ILLUSTRATIVE}
source = {"expected_new_defects_1wk": "Musa-Okumoto forecast (real data)",
          "last_week_discovery": f"Musa SYS1, week {last_full_week} (real data)",
          "predictor_recall": f"KC1 logistic model, threshold {best['threshold']} (real data)",
          "open_critical_defects": "illustrative", "test_pass_rate_pct": "illustrative"}

ops = {"<=": lambda v, lim: v <= lim, ">=": lambda v, lim: v >= lim}
rows = []
for metric, op, limit, weight in EXIT_CRITERIA:
    v = state[metric]
    ok = ops[op](v, limit)
    rows.append({"criterion": metric, "rule": f"{op} {limit}", "actual": round(v, 3),
                 "met": "YES" if ok else "NO", "weight": weight,
                 "points": weight if ok else 0, "source": source[metric]})
res = pd.DataFrame(rows)
res.to_csv(BASE / "results" / "readiness_score.csv", index=False)

score = int(res["points"].sum())
assert int(res["weight"].sum()) == 100                       # self-check: weights = 100
print(res.to_string(index=False))
print(f"\nREADINESS SCORE: {score} / 100   (release threshold: {READY_SCORE_MIN})")
print("VERDICT:", "READY by exit criteria" if score >= READY_SCORE_MIN else "NOT READY by exit criteria")
print("Criteria not met:", ", ".join(res.loc[res["met"] == "NO", "criterion"]) or "none")

# ---- chart ----
plt.figure(figsize=(8, 3.8))
colors = ["#2e8b57" if m == "YES" else "#c0392b" for m in res["met"]]
plt.barh(res["criterion"], res["weight"], color=colors)
plt.gca().invert_yaxis()
plt.xlabel("Weight (points). Green = met, red = not met")
plt.title(f"Release readiness: {score}/100 (needs {READY_SCORE_MIN})")
plt.tight_layout()
plt.savefig(BASE / "results" / "readiness_score.png", dpi=200)
print("Saved results/readiness_score.png")
