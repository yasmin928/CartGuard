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

required_files = [R / "forecast_next_cycles.csv", R / "threshold_sweep.csv", R / "readiness_score.csv"]
missing_files = [str(f.relative_to(BASE)) for f in required_files if not f.exists()]
if missing_files:
    st.error("Missing required files:")
    for file in missing_files:
        st.write(f"- {file}")
    st.stop()

# ---- project data (read only, never overwritten) ----
fc0 = pd.read_csv(R / "forecast_next_cycles.csv")
sw0 = pd.read_csv(R / "threshold_sweep.csv")
rd0 = pd.read_csv(R / "readiness_score.csv")


def marginal(f):
    return np.diff(np.concatenate([[0.0], f["expected_new_defects"].to_numpy(float)]))


def upload(label, base, cols, name):
    """Return the user's CSV if it is valid, otherwise the project table."""
    st.download_button(f"Download {name} template", base.to_csv(index=False), name, "text/csv")
    file = st.file_uploader(label, type="csv", key=name)
    if file is None:
        return base.copy()
    try:
        df = pd.read_csv(file)
        df[cols] = df[cols].apply(pd.to_numeric)
        if df.empty or df[cols].isna().any().any():
            raise ValueError("the file has empty values")
    except Exception as err:
        st.error(f"{name} not used. It needs numeric columns {', '.join(cols)} ({err}).")
        return base.copy()
    return df


# ---- data source ----
sb = st.sidebar
mode = sb.radio("Data source", ["My project", "My data"], help="My data never changes the project files.")
mine = mode == "My data"
fc, sw = fc0.copy(), sw0.copy()

if mine:
    with st.expander("Update your data", expanded=True):
        a, b_ = st.columns(2)
        with a:
            fc = upload("Defect forecast (cumulative, one row per week)", fc0,
                        ["extra_test_weeks", "expected_new_defects"], "forecast_next_cycles.csv")
        with b_:
            sw = upload("Predictor threshold sweep", sw0,
                        ["precision", "recall", "total_cost"], "threshold_sweep.csv")
        st.write("Or edit the forecast here:")
        fc = st.data_editor(fc, hide_index=True, num_rows="dynamic", key=f"ed_{hash(fc.to_csv())}")
        v = fc["expected_new_defects"]
        if len(fc) < 8 or v.isna().any() or fc["extra_test_weeks"].isna().any() or (marginal(fc) < 0).any():
            st.error("The forecast needs at least 8 complete weeks with cumulative values that never fall. "
                     "The project forecast is used until this is fixed.")
            fc = fc0.copy()

marg = marginal(fc)

# ---- assumptions ----
E, F = copy.deepcopy(ECON), copy.deepcopy(FIN)
sb.header("Change the assumptions")
sb.subheader("Cost of an escaped defect")
E["share_sessions_affected_critical"] = sb.slider("Sessions hit by a critical defect (%)", 0.02, 0.50, E["share_sessions_affected_critical"] * 100, 0.01) / 100
E["p_trigger"] = sb.slider("Chance an escaped defect is triggered", 0.10, 1.00, E["p_trigger"], 0.05)
E["abandonment_rate"] = sb.slider("Cart abandonment after a failure (Baymard 70.22% proxy)", 0.30, 1.00, E["abandonment_rate"], 0.01)
E["outage_hours_critical"] = sb.slider("Hours to resolve a critical defect", 0.5, 8.0, float(E["outage_hours_critical"]), 0.5)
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

if mine:
    shown = {"share_sessions_affected_critical", "p_trigger", "abandonment_rate", "outage_hours_critical",
             "cycle_cost_usd", "delay_cost_usd", "post_release_multiplier", "share_releases_needing_extra",
             "decision_realization", "max_extra_weeks", "discount_rate", "setup_cost_usd"}
    with sb.expander("Your other company inputs"):
        for tag, d in (("ECON", E), ("FIN", F)):
            for key, val in list(d.items()):
                if key not in shown and isinstance(val, (int, float)) and not isinstance(val, bool):
                    new = st.number_input(key.replace("_", " "), value=float(val), format="%.4f", key=tag + key)
                    d[key] = int(new) if isinstance(val, int) and new.is_integer() else new


def headline(e, f, forecast, sweep, score):
    loss, value, week = econ_values(e)
    m = marginal(forecast)
    best = sweep.loc[sweep["total_cost"].idxmin()]
    now = m[0] * (loss + e["fix_cost_in_test_usd"] * e["post_release_multiplier"])
    test = week + m[0] * e["fix_cost_in_test_usd"]
    return {"Predictor precision (%)": best["precision"] * 100, "Predictor recall (%)": best["recall"] * 100,
            "Expected new defects, next 4 weeks": forecast["expected_new_defects"].iloc[3],
            "Release-readiness score": score, "EMV advantage of testing (USD)": now - test,
            "NPV (USD)": business_case(e, f, m)["npv"]}


exp_loss, nv, wc = econ_values(E)
lam1 = float(marg[0])
fix_t = E["fix_cost_in_test_usd"]; fix_p = fix_t * E["post_release_multiplier"]
emv_a = lam1 * (exp_loss + fix_p)          # release now
emv_b = wc + lam1 * fix_t                  # test one more week
n_star = wc / nv
best_row = sw.loc[sw["total_cost"].idxmin()]

# ---- readiness ----
project_score = int(rd0["points"].sum())
score, rd = project_score, rd0
if mine:
    with st.expander("Your release-readiness inputs"):
        c = st.columns(3)
        crit = c[0].number_input("Open critical defects", 0, 1000, 1)
        rate = c[1].number_input("Test pass rate (%)", 0.0, 100.0, 96.0)
        last = c[2].number_input("Defects found last week", 0, 1000, 3)
    recall = float(best_row["recall"])
    rd = pd.DataFrame([
        ("Open critical defects", "0", crit, crit == 0, 30),
        ("New defects next week", "<= 3", round(lam1, 1), round(lam1, 1) <= 3, 25),
        ("Test pass rate (%)", ">= 95", rate, rate >= 95, 20),
        ("Last-week discoveries", "<= 3", last, last <= 3, 15),
        ("Predictor recall (%)", ">= 80", round(recall * 100, 1), recall >= 0.80, 10),
    ], columns=["criterion", "rule", "actual", "met", "weight"])
    rd["points"] = rd["weight"] * rd["met"]
    score = int(rd["points"].sum())

# ---- headline KPIs required by the brief ----
current = headline(E, F, fc, sw, score)
k = st.columns(5)
k[0].metric("Predictor precision", f"{current['Predictor precision (%)']:.1f}%")
k[1].metric("Predictor recall", f"{current['Predictor recall (%)']:.1f}%")
k[2].metric("Expected new defects, next 4 weeks", f"{current['Expected new defects, next 4 weeks']:.1f}")
k[3].metric("Release-readiness score", f"{score}/100", delta="not ready" if score < 80 else "ready", delta_color="inverse" if score < 80 else "normal")
k[4].metric("EMV advantage of testing (USD)", f"{emv_a - emv_b:,.0f}")

if mine:
    project = headline(ECON, FIN, fc0, sw0, project_score)
    comp = pd.DataFrame({"result": list(project), "my project": list(project.values()),
                         "your data": [current[n] for n in project]})
    comp["difference"] = comp["your data"] - comp["my project"]
    st.subheader("Your data compared with the project")
    st.dataframe(comp.round(1), hide_index=True)
    st.download_button("Download comparison", comp.to_csv(index=False), "comparison.csv", "text/csv")

t1, t2, t3, t4, t5, t6 = st.tabs(["1. Decision", "2. Business case", "3. Sensitivity", "4. Real data", "5. Self-checks", "6. Lenses"])
b = business_case(E, F, marg)

with t1:
    c = st.columns(4)
    c[0].metric("Value of catching 1 defect", f"{nv:,.0f}")
    c[1].metric("Cost of one extra week", f"{wc:,.0f}")
    c[2].metric("Break-even defects per week", f"{n_star:.2f}")
    c[3].metric("Forecast defects, week 1", f"{lam1:.1f}")
    c = st.columns(2)
    c[0].metric("EMV: release now", f"{emv_a:,.0f}")
    c[1].metric("EMV: test one more week", f"{emv_b:,.0f}", delta=f"{emv_a - emv_b:,.0f} cheaper" if emv_b < emv_a else f"{emv_b - emv_a:,.0f} dearer", delta_color="normal" if emv_b < emv_a else "off")
    (st.warning if emv_b < emv_a else st.success)("RECOMMENDATION: " + ("TEST ONE MORE WEEK (no-go for releasing now)" if emv_b < emv_a else "RELEASE NOW (extra testing does not pay)"))
    wk = pd.DataFrame({"week": fc["extra_test_weeks"], "defects_caught": marg.round(2)})
    wk["net_value"] = (marg * nv - wc).round(0)
    st.subheader("Net value of each extra test week (USD)")
    st.bar_chart(wk.set_index("week")["net_value"])
    st.dataframe(wk, hide_index=True)

with t2:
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
    base_npv = b["npv"]
    drivers = {"Loss per escape (sessions hit)": "share_sessions_affected_critical", "Extra test week cost": "cycle_cost_usd",
               "Releases needing extra testing": "share_releases_needing_extra", "Benefit realised": "decision_realization",
               "Delay cost": "delay_cost_usd", "Post-release multiplier": "post_release_multiplier",
               "Setup cost": "setup_cost_usd", "Discount rate": "discount_rate"}

    def npv_with(key, f):
        e, ff = copy.deepcopy(E), copy.deepcopy(F)
        d = e if key in e else ff
        d[key] = min(d[key] * f, 1.0) if key in ("share_releases_needing_extra", "decision_realization") else d[key] * f
        return business_case(e, ff, marg)["npv"]

    rows = [{"driver": n, "-30%": npv_with(key, 0.7) - base_npv, "+30%": npv_with(key, 1.3) - base_npv} for n, key in drivers.items()]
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
    st.write("Defect curve, readiness score and model checks from the project data.")
    if (R / "discovery_curve.png").exists():
        st.image(str(R / "discovery_curve.png"), caption="Musa SYS1: cumulative defects vs execution time")
    for f, title in [("model_comparison.csv", "Model comparison"), ("backtest.csv", "Back-test"), ("readiness_score.csv", f"Release readiness ({project_score}/100 in the project data)")]:
        if (R / f).exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(R / f), hide_index=True)
    if mine:
        st.subheader(f"Your release readiness ({score}/100)")
        st.dataframe(rd, hide_index=True)

with t5:
    st.write("Automatic checks written by BIS-TD-45-EC_run_all.py. They verify the project results, not uploaded data.")
    if (R / "self_checks.csv").exists():
        chk = pd.read_csv(R / "self_checks.csv")
        st.metric("Checks passed", f"{(chk['result'] == 'PASS').sum()} of {len(chk)}")
        st.dataframe(chk, hide_index=True)
    else:
        st.info("Run python BIS-TD-45-EC_run_all.py first to create the checks.")
    if (R / "traceability.csv").exists():
        st.subheader("Traceability")
        st.dataframe(pd.read_csv(R / "traceability.csv"), hide_index=True)

with t6:
    st.write("The same decision read through six lenses. Calculated values follow the sidebar and data source; "
             "values marked 'reported' are the fixed project results from the presentation.")
    years = [y for y in b["years"] if y > 0]
    annuity = sum(1 / (1 + F["discount_rate"]) ** y for y in years)
    benefit, fixed = float(b["benefit"][-1]), float(b["cost"][-1])

    st.subheader("Digital twin: what-if")
    st.caption("CartGuard is a digital model today: data is loaded by hand.")
    total = marg.sum() * (exp_loss + fix_p)
    twin = pd.DataFrame({"extra weeks": range(len(marg) + 1),
                         "expected cost": np.concatenate([[total], total - np.cumsum(marg * nv - wc)])})
    st.metric("Cheapest plan (extra weeks)", int(twin["expected cost"].idxmin()))
    st.bar_chart(twin.set_index("extra weeks"))

    st.subheader("Resilience economics")
    hours = st.slider("Recovery hours after faster-recovery investment", 0.5, 8.0, 1.2, 0.1)
    faster = copy.deepcopy(E); faster["outage_hours_critical"] = hours
    new_loss, new_value, _ = econ_values(faster)
    c = st.columns(3)
    c[0].metric("Loss per escape now (USD)", f"{exp_loss:,.0f}")
    c[1].metric("With this recovery time (USD)", f"{new_loss:,.0f}")
    c[2].metric("New break-even defects per week", f"{wc / new_value:.2f}")
    st.caption("Reported: time between failures grew from 150 s to 1,367 s; faster recovery NPV 75,438 USD.")

    st.subheader("CapEx and OpEx: build or buy")
    c = st.columns(3)
    buy_setup = c[0].number_input("Buy: setup cost (USD)", 0, 100000, 1500, 500)
    analyst = c[1].number_input("Buy: analyst cost per year (USD)", 0, 100000, 6000, 500)
    price = c[2].number_input("Subscription per year (USD)", 0, 100000, 9000, 500)
    buy = -buy_setup + (benefit - analyst - price) * annuity
    breakeven = benefit - analyst - (b["npv"] + buy_setup) / annuity
    c = st.columns(3)
    c[0].metric("NPV build (USD)", f"{b['npv']:,.0f}")
    c[1].metric("NPV buy (USD)", f"{buy:,.0f}")
    c[2].metric("Buying wins below (USD a year)", f"{breakeven:,.0f}")

    st.subheader("Lifecycle and maintenance: yearly value (USD)")
    rar = float(b["rar_avoided_yr"])
    maint = rar * (fix_p - fix_t) / exp_loss
    c = st.columns(4)
    c[0].metric("Maintenance saved", f"{maint:,.0f}")
    c[1].metric("Revenue at risk avoided", f"{rar:,.0f}")
    c[2].metric("Extra test cost", f"{maint + rar - benefit:,.0f}")
    c[3].metric("Net benefit", f"{benefit:,.0f}")
    st.caption(f"Fixed OpEx: {fixed:,.0f} USD a year.")

    st.subheader("Green software: carbon of one extra test week")
    c = st.columns(3)
    kwh = c[0].number_input("Energy (kWh)", 0.0, 100000.0, 823.0)
    grid_g = c[1].number_input("Grid intensity (g CO2e per kWh)", 0.0, 2000.0, 458.0)
    embodied = c[2].number_input("Embodied carbon (kg)", 0.0, 10000.0, 58.0)
    st.metric("kg CO2e per extra test week", f"{kwh * grid_g / 1000 + embodied:,.0f}")
    st.caption("Reported: 2,088 kg a year; testing only flagged modules saves 1,116 kg a year.")

    st.subheader("Industry 5.0: evidence and gaps")
    st.table(pd.DataFrame([
        ("Human-centric", "Tool recommends, people decide; sliders; traceable numbers", "No study with real release managers"),
        ("Sustainable", "Carbon of testing measured; selective testing option", "Energy figures are illustrative, not metered"),
        ("Resilient", "Real MTBF growth; recovery-speed economics", "No live incident data"),
    ], columns=["Pillar", "Evidence in CartGuard", "Gap"]))
