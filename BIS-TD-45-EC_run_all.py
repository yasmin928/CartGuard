"""CartGuard (BIS-TD-45-EC) - run the whole pipeline, then run the self-checks.
Usage:  python BIS-TD-45-EC_run_all.py"""
import subprocess, sys, pathlib
import numpy as np
import pandas as pd
from inputs import ECON, FIN, EXIT_CRITERIA
from model import econ_values, business_case

BASE = pathlib.Path(__file__).parent
R = BASE / "results"; R.mkdir(exist_ok=True)
STEPS = ["02b_threshold_sweep.py", "01_curve.py", "03_readiness.py", "04_emv.py", "05_finance.py"]

print("=== CartGuard pipeline ===")
log = []
for f in STEPS:
    if not (BASE / f).exists():
        print(f"  MISSING  {f}"); log.append(f"{f}: MISSING"); continue
    p = subprocess.run([sys.executable, f], cwd=BASE, capture_output=True, text=True)
    print(f"  {'OK     ' if p.returncode == 0 else 'FAILED '}  {f}")
    log.append(f"===== {f} (exit {p.returncode}) =====\n{p.stdout}\n{p.stderr}")
(R / "run_log.txt").write_text("\n".join(log), encoding="utf-8")

# ---------------- self-checks ----------------
checks = []
def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, f"error: {e}"
    checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})

ex = pd.read_csv(BASE / "data" / "musa_sys1_exec.csv")
wk = pd.read_csv(BASE / "data" / "musa_sys1.csv")
sw = pd.read_csv(R / "threshold_sweep.csv")
fc = pd.read_csv(R / "forecast_next_cycles.csv")
emv = pd.read_csv(R / "emv_comparison.csv")
cf = pd.read_csv(R / "cash_flow.csv")
rd = pd.read_csv(R / "readiness_score.csv")
bt = pd.read_csv(R / "backtest.csv")
marg = np.diff(np.concatenate([[0.0], fc["expected_new_defects"].to_numpy(float)]))
exp_loss, nv, wc = econ_values(ECON)
b = business_case(ECON, FIN, marg)

check("Musa data has 136 failures", lambda: (len(ex) == 136, f"{len(ex)} rows"))
check("Weekly failures add up to 136", lambda: (int(wk['cumulative'].iloc[-1]) == 136, f"{int(wk['cumulative'].iloc[-1])}"))
check("Musa execution time totals 88,682 s", lambda: (int(ex['interfailure_exec_time_s'].sum()) == 88682, f"{int(ex['interfailure_exec_time_s'].sum())}"))
kc1 = BASE / "data" / "kc1.csv"
check("KC1 has 2,109 modules, 326 defective", lambda: ((lambda d: (len(d) == 2109 and int(d['defects'].astype(bool).sum()) == 326, f"{len(d)} rows"))(pd.read_csv(kc1))))
check("Threshold sweep: TP + FN is constant", lambda: ((sw['TP'] + sw['FN']).nunique() == 1, f"TP+FN = {int((sw['TP'] + sw['FN']).iloc[0])}"))
check("Forecast grows with extra weeks", lambda: (bool((np.diff(fc['expected_new_defects']) > 0).all()), "monotonic increase"))
check("Back-test error within 10 failures (k>=80)", lambda: (bool((bt[bt['fit_on_first_k_failures'] >= 80]['error'].abs() <= 10).all()), str(bt['error'].tolist())))
check("Exit-criteria weights sum to 100", lambda: (sum(c[3] for c in EXIT_CRITERIA) == 100 and int(rd['weight'].sum()) == 100, "100"))
check("Severity mix sums to 1", lambda: (abs(sum(ECON['severity_mix'].values()) - 1) < 1e-9, "1.0"))
a_emv = float(emv.loc[0, "EMV"]); an = float(marg[0] * (exp_loss + ECON["fix_cost_in_test_usd"] * ECON["post_release_multiplier"]))
check("Monte Carlo EMV matches analytic EMV (3%)", lambda: (abs(a_emv - an) / an < 0.03, f"MC {a_emv:,.0f} vs analytic {an:,.0f}"))
check("NPV: PV(benefits) - PV(costs) = NPV", lambda: (abs(b['pv_benefits'] - b['pv_costs'] - b['npv']) < 1e-6, f"{b['npv']:,.0f}"))
check("NPV matches the cash-flow table", lambda: (abs(cf['pv_net'].sum() - b['npv']) < 5, f"table {cf['pv_net'].sum():,.0f}"))
chk = pd.DataFrame(checks); chk.to_csv(R / "self_checks.csv", index=False)
print("\n=== Self-checks ===\n" + chk.to_string(index=False))
print(f"\n{(chk['result'] == 'PASS').sum()} of {len(chk)} checks passed")

# ---------------- traceability: every reported number -> file -> script ----------------
best = sw.loc[sw["total_cost"].idxmin()]
mc = pd.read_csv(R / "model_comparison.csv"); bm = mc.loc[mc["AIC"].idxmin()]
be = pd.read_csv(R / "break_even.csv")
rows = [
 ("Best growth model (lowest AIC)", f"{bm['model']} (RMSE {bm['RMSE_failures']})", "model_comparison.csv", "01_curve.py"),
 ("Expected new defects, 1 extra week", f"{marg[0]:.1f}", "forecast_next_cycles.csv", "01_curve.py"),
 ("Cheapest flagging threshold", f"{best['threshold']}", "threshold_sweep.csv", "02b_threshold_sweep.py"),
 ("Predictor recall at that threshold", f"{best['recall']:.3f}", "threshold_sweep.csv", "02b_threshold_sweep.py"),
 ("Predictor precision at that threshold", f"{best['precision']:.3f}", "threshold_sweep.csv", "02b_threshold_sweep.py"),
 ("Readiness score (of 100)", f"{int(rd['points'].sum())}", "readiness_score.csv", "03_readiness.py"),
 ("Value of catching one defect (USD)", f"{nv:,.0f}", "computed by model.py from inputs.py", "04_emv.py"),
 ("Cost of one extra test week (USD)", f"{wc:,.0f}", "computed by model.py from inputs.py", "04_emv.py"),
 ("Break-even defects per week", f"{wc / nv:.2f}", "computed by model.py from inputs.py", "04_emv.py"),
 ("EMV release now (USD)", f"{emv.loc[0, 'EMV']:,}", "emv_comparison.csv", "04_emv.py"),
 ("EMV test one more week (USD)", f"{emv.loc[1, 'EMV']:,}", "emv_comparison.csv", "04_emv.py"),
 ("NPV, 3 years (USD)", f"{b['npv']:,.0f}", "cash_flow.csv", "05_finance.py"),
 ("ROI", f"{b['roi'] * 100:.0f}%", "cash_flow.csv", "05_finance.py"),
 ("Benefit-cost ratio", f"{b['bcr']:.2f}", "cash_flow.csv", "05_finance.py"),
 ("Payback (years)", f"{b['payback_years']:.2f}", "cash_flow.csv", "05_finance.py"),
 ("Revenue-at-risk avoided per year (USD)", f"{b['rar_avoided_yr']:,.0f}", "cash_flow.csv", "05_finance.py"),
 ("Break-even share of sessions hit", f"{float(be.loc[0, 'break_even_value']) * 100:.3f}%", "break_even.csv", "05_finance.py")]
pd.DataFrame(rows, columns=["reported_number", "value", "source_file", "produced_by"]).to_csv(R / "traceability.csv", index=False)
print("Saved results/self_checks.csv and results/traceability.csv")
