"""Step 3 - Defect discovery curve on REAL data (Musa SYS1, 136 failures).
Time axis = cumulative EXECUTION time (the standard way for Musa data).
Compares 3 growth models, back-tests them, and forecasts the next test cycle."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/musa_sys1_exec.csv")
tau = df["cum_exec_time_s"].to_numpy(float)
n = df["fault_no"].to_numpy(float)
N = len(n)
S = 1e-4                                   # rescale time (numerical stability)
CYCLE = tau[-1] / (df["day"].max() / 7)    # average execution seconds per test week

def go(x, a, b):  return a * (1 - np.exp(-b * x))                  # Goel-Okumoto
def ds(x, a, b):  return a * (1 - (1 + b * x) * np.exp(-b * x))    # Delayed S-shaped
def lo(x, l0, th): return np.log1p(l0 * th * x) / th               # Musa-Okumoto (log)

MODELS = {"Goel-Okumoto": (go, [200, 1], ([1, 1e-4], [1e4, 50])),
          "Delayed S-shaped": (ds, [200, 1], ([1, 1e-4], [1e4, 50])),
          "Musa-Okumoto (log)": (lo, [30, 0.05], ([1e-3, 1e-6], [1e4, 50]))}

def fit(name, k):
    f, p0, bd = MODELS[name]
    p, _ = curve_fit(f, tau[:k] * S, n[:k], p0=p0, bounds=bd, maxfev=100000)
    sse = float(np.sum((n[:k] - f(tau[:k] * S, *p)) ** 2))
    return f, p, np.sqrt(sse / k), k * np.log(sse / k) + 4          # RMSE, AIC

# 1) model comparison on all 136 failures
rows = []
for name in MODELS:
    f, p, rmse, aic = fit(name, N)
    rows.append({"model": name, "param1": round(p[0], 3), "param2": round(p[1], 4),
                 "RMSE_failures": round(rmse, 2), "AIC": round(aic, 1)})
cmp_ = pd.DataFrame(rows); cmp_.to_csv("results/model_comparison.csv", index=False)
print("MODEL COMPARISON (lower RMSE/AIC = better)\n", cmp_.to_string(index=False))
best = cmp_.loc[cmp_["AIC"].idxmin(), "model"]
print("Chosen model:", best, "\n")

# 2) back-test: fit on the first k failures, forecast the total at the real end
bt = []
for k in [60, 80, 100, 120]:
    f, p, _, _ = fit(best, k)
    pred = float(f(tau[-1] * S, *p))
    bt.append({"fit_on_first_k_failures": k, "forecast_total_at_end": round(pred),
               "actual_total": N, "error": round(pred - N)})
bt = pd.DataFrame(bt); bt.to_csv("results/backtest.csv", index=False)
print("BACK-TEST\n", bt.to_string(index=False), "\n")

# 3) forecast: defects the NEXT test cycle(s) should still find
f, p, _, _ = fit(best, N)
rows = []
for cycles in range(1, 13):
    new = float(f((tau[-1] + cycles * CYCLE) * S, *p) - f(tau[-1] * S, *p))
    rows.append({"extra_test_weeks": cycles, "expected_new_defects": round(new, 1)})
fc = pd.DataFrame(rows); fc.to_csv("results/forecast_next_cycles.csv", index=False)
print("FORECAST (average test week = %.0f s of execution)\n" % CYCLE, fc.to_string(index=False))
assert len(df) == 136 and abs(tau[-1] - df["interfailure_exec_time_s"].sum()) < 1e-6   # self-check

# 4) chart
xx = np.linspace(0, tau[-1] * 1.5, 300)
plt.figure(figsize=(8, 4.6))
plt.scatter(tau / 3600, n, s=8, color="black", label="Musa SYS1 (real data)", zorder=5)
for name in MODELS:
    ff, pp, _, _ = fit(name, N)
    plt.plot(xx / 3600, ff(xx * S, *pp), label=name)
plt.axvline(tau[-1] / 3600, linestyle=":", color="gray")
plt.title("Cumulative defects vs. execution time: three growth models")
plt.xlabel("Cumulative execution time (hours)"); plt.ylabel("Cumulative defects found")
plt.ylim(0, 260); plt.legend(); plt.tight_layout()
plt.savefig("results/discovery_curve.png", dpi=200)
print("\nSaved results/discovery_curve.png")
