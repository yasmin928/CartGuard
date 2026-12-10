"""BIS-TD-45-EC - interactive dashboard (Streamlit)."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from inputs import ECON, FIN
from model import econ_values, business_case

BASE = Path(__file__).resolve().parent
R = BASE / "results"

st.set_page_config(page_title="BIS-TD-45-EC", layout="wide")

# Check required files
required_files = [
    R / "results" / "forecast_next_cycles.csv",
    R / "threshold_sweep.csv",
    R / "readiness_score.csv",
]

missing_files = [str(f.relative_to(BASE)) for f in required_files if not f.exists()]

if missing_files:
    st.error("Missing required files:")
    for file in missing_files:
        st.write(f"- {file}")
    st.stop()

fc = pd.read_csv(R / "results" / "forecast_next_cycles.csv")
marg = np.diff(np.concatenate([[0.0], fc["expected_new_defects"].to_numpy(float)]))

E, F = copy.deepcopy(ECON), copy.deepcopy(FIN)
sb = st.sidebar
sb.header("Change the assumptions")
sb.subheader("Cost of an escaped defect")
E["share_sessions_affected_critical"] = sb.slider("Sessions hit by a critical defect (%)", 0.02, 0.50, E["share_sessions_affected_critical"] * 100, 0.01) / 100
E["p_trigger"] = sb.slider("Chance an escaped defect is triggered", 0.10, 1.00, E["p_trigger"], 0.05)
E["abandonment_rate"] = sb.slider("Cart abandonment after a failure (Baymard 70.22% proxy)", 0.30, 1.00, E["abandonment_rate"], 0.01)
E["outage_hours_critical"] = sb.slider("Hours to resolve a critical defect", 0.5, 8.0, E["outage_hours_critical"], 0.5)
sb.subheader("Test and release costs")
E["cycle_cost_usd"] = sb.slider("Extra test week cost (USD)", 2000, 30000, int(E["cycle_cost_usd"]), 500)
E["delay_cost_usd"] = sb.slider("Cost of delaying release one week (USD)", 0, 30000, int(E["delay_cost_usd"]), 500)
E["post_release_multiplier"] = sb.slider("Post-release fix cost multiplier", 2, 30, int(E["post_release_multiplier"]))
sb.subheader("Investment case")
F["share_releases_needing_extra"] = sb.slider("Releases needing extra testing", 0.05, 1.00, F["share_releases_needing_extra"], 0.05)
F["decision_realization"] = sb.slider("Share of forecast benefit realised", 0.10, 1.00, F["decision_realization"], 0.05)
F["max_extra_weeks"] = sb.slider("Max extra test weeks per release", 1, 8, int(F["max_extra_weeks"]))
F["discount_rate"] = sb.slider("Discount rate", 0.00, 0.25, F["discount_rate"], 0.01)
F["setup_cost_usd"] = sb.slider("One-off setup cost (USD)", 1000, 60000, int(F["setup_cost_usd"]), 500)

exp_loss, nv, wc = econ_values(E)
lam1 = float(marg[0])
fix_t = E["fix_cost_in_test_usd"]; fix_p = fix_t * E["post_release_multiplier"]
emv_a = lam1 * (exp_loss + fix_p)          # release now
emv_b = wc + lam1 * fix_t                  # test one more week
n_star = wc / nv

# ---- headline KPIs required by the brief ----
sw = pd.read_csv(R / "threshold_sweep.csv"); best_row = sw.loc[sw["total_cost"].idxmin()]
rd = pd.read_csv(R / "readiness_score.csv"); score = int(rd["points"].sum())
k = st.columns(5)
k[0].metric("Predictor precision", f"{best_row['precision'] * 100:.1f}%")
k[1].metric("Predictor recall", f"{best_row['recall'] * 100:.1f}%")
k[2].metric("Expected new defects, next 4 weeks", f"{fc['expected_new_defects'].iloc[3]:.1f}")
k[3].metric("Release-readiness score", f"{score}/100", delta="not ready" if score < 80 else "ready", delta_color="inverse" if score < 80 else "normal")
k[4].metric("EMV advantage of testing (USD)", f"{emv_a - emv_b:,.0f}")
t1, t2, t3, t4, t5 = st.tabs(["1. Decision", "2. Business case", "3. Sensitivity", "4. Real data", "5. Self-checks"])

with t1:
    c = st.columns(4)
    c[0].metric("Value of catching 1 defect", f"{nv:,.0f}")
    c[1].metric("Cost of one extra week", f"{wc:,.0f}")
    c[2].metric("Break-even defects per week", f"{n_star:.2f}")
    c[3].metric("Forecast defects, week 1", f"{lam1:.1f}")
    c = st.columns(2)
    c[0].metric("EMV: release now", f"{emv_a:,.0f}")
    c[1].metric("EMV: test one more week", f"{emv_b:,.0f}", delta=f"{emv_a - emv_b:,.0f} cheaper" if emv_b < emv_a else f"{emv_b - emv_a:,.0f} dearer", delta_color="normal" if emv_b < emv_a else "inverse")
    (st.warning if emv_b < emv_a else st.success)("RECOMMENDATION: " + ("TEST ONE MORE WEEK (no-go for releasing now)" if emv_b < emv_a else "RELEASE NOW (extra testing does not pay)"))
    wk = pd.DataFrame({"week": fc["extra_test_weeks"], "defects_caught": marg.round(2)})
    wk["net_value"] = (marg * nv - wc).round(0)
    st.subheader("Net value of each extra test week (USD)")
    st.bar_chart(wk.set_index("week")["net_value"])
    st.dataframe(wk, hide_index=True)

with t2:
    b = business_case(E, F, marg)
    c = st.columns(4)
    c[0].metric("NPV (USD)", f"{b['npv']:,.0f}")
    c[1].metric("ROI", f"{b['roi'] * 100:,.0f}%")
    c[2].metric("Benefit-cost ratio", f"{b['bcr']:.2f}")
    c[3].metric("Payback", f"{b['payback_years']:.2f} years" if b["payback_years"] is not None else "not in horizon")
    st.metric("Revenue-at-risk avoided per year (USD)", f"{b['rar_avoided_yr']:,.0f}")
    cf = pd.DataFrame({"year": b["years"], "benefit": b["benefit"].round(0), "cost": b["cost"].round(0),
                       "net": b["net"].round(0), "cumulative_net": b["cum_net"].round(0)})
    st.subheader("Cumulative net cash flow (USD)")
    st.line_chart(cf.set_index("year")["cumulative_net"])
    st.dataframe(cf, hide_index=True)

with t3:
    base_npv = business_case(E, F, marg)["npv"]
    drivers = {"Loss per escape (sessions hit)": "share_sessions_affected_critical", "Extra test week cost": "cycle_cost_usd",
               "Releases needing extra testing": "share_releases_needing_extra", "Benefit realised": "decision_realization",
               "Delay cost": "delay_cost_usd", "Post-release multiplier": "post_release_multiplier",
               "Setup cost": "setup_cost_usd", "Discount rate": "discount_rate"}
    def npv_with(key, f):
        e, ff = copy.deepcopy(E), copy.deepcopy(F)
        d = e if key in e else ff
        d[key] = min(d[key] * f, 1.0) if key in ("share_releases_needing_extra", "decision_realization") else d[key] * f
        return business_case(e, ff, marg)["npv"]
    rows = [{"driver": n, "-30%": npv_with(k, 0.7) - base_npv, "+30%": npv_with(k, 1.3) - base_npv} for n, k in drivers.items()]
    tor = pd.DataFrame(rows)
    tor["swing"] = (tor["+30%"] - tor["-30%"]).abs()
    st.subheader(f"Change in NPV when each input moves by 30% (base NPV {base_npv:,.0f})")
    st.bar_chart(tor.sort_values("swing", ascending=False).set_index("driver")[["-30%", "+30%"]], horizontal=True)
    base_share = E["share_sessions_affected_critical"]
    grid = np.linspace(base_share * 0.05, base_share * 3, 300)
    vals = [npv_with("share_sessions_affected_critical", g / base_share) for g in grid]
    root = next((grid[i] for i in range(len(grid) - 1) if vals[i] * vals[i + 1] <= 0), None)
    st.info(f"Break-even for the share of sessions hit by a critical defect: {root * 100:.3f}% (current {base_share * 100:.3f}%)." if root else "NPV keeps its sign across the tested range of this input.")

with t4:
    st.write("Defect curve, readiness score and model checks produced by the earlier steps.")
    if (R / "discovery_curve.png").exists():
        st.image(str(R / "discovery_curve.png"), caption="Musa SYS1: cumulative defects vs execution time")
    for f, title in [("model_comparison.csv", "Model comparison"), ("backtest.csv", "Back-test"), ("readiness_score.csv", "Release readiness (45/100 in the base data)")]:
        if (R / f).exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(R / f), hide_index=True)

with t5:
    st.write("Automatic checks written by BIS-TD-45-EC_run_all.py, and the link from every reported number to its source file.")
    if (R / "self_checks.csv").exists():
        chk = pd.read_csv(R / "self_checks.csv")
        st.metric("Checks passed", f"{(chk['result'] == 'PASS').sum()} of {len(chk)}")
        st.dataframe(chk, hide_index=True)
    else:
        st.info("Run python BIS-TD-45-EC_run_all.py first to create the checks.")
    if (R / "traceability.csv").exists():
        st.subheader("Traceability")
        st.dataframe(pd.read_csv(R / "traceability.csv"), hide_index=True)
