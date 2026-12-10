"""Step 7 - 3-year NPV, ROI, payback, scenarios, sensitivity and break-even."""
import os
import copy
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from inputs import ECON, FIN
from model import business_case

BASE = pathlib.Path(__file__).parent
os.makedirs(BASE / "results", exist_ok=True)

fc = pd.read_csv(BASE / "results" / "forecast_next_cycles.csv")
cum = fc["expected_new_defects"].to_numpy(float)
marg = np.diff(np.concatenate([[0.0], cum]))

def run(over=None):
    E, F = copy.deepcopy(ECON), copy.deepcopy(FIN)
    for k, v in (over or {}).items():
        (E if k in E else F)[k] = v
    return business_case(E, F, marg)

# ---------------- 1. Base case ----------------
b = run()
cf = pd.DataFrame({"year": b["years"], "benefit": b["benefit"].round(0), "cost": b["cost"].round(0),
                   "net": b["net"].round(0), "discount_factor": b["df"].round(4),
                   "pv_net": (b["net"] * b["df"]).round(0), "cumulative_net": b["cum_net"].round(0)})
cf.to_csv(BASE / "results" / "cash_flow.csv", index=False)
assert abs(cf["pv_net"].sum() - b["npv"]) < 5                       # self-check: PV(net) = NPV
assert abs(b["pv_benefits"] - b["pv_costs"] - b["npv"]) < 1e-6      # self-check: PV(B)-PV(C) = NPV
print("BASE CASE (3 years, 10% discount rate, USD)\n", cf.to_string(index=False))
print(f"\n  NPV                         : {b['npv']:,.0f}")
print(f"  ROI                         : {b['roi']*100:.0f}%")
print(f"  Benefit-cost ratio          : {b['bcr']:.2f}")
print(f"  Payback                     : {b['payback_years']:.2f} years" if b["payback_years"] is not None else "  Payback: not within horizon")
print(f"  Revenue-at-risk avoided/year: {b['rar_avoided_yr']:,.0f}\n")

# ---------------- 2. Best / base / worst ----------------
scen = {
    "worst": {"share_sessions_affected_critical": 0.0006, "share_releases_needing_extra": 0.10,
              "decision_realization": 0.5, "cycle_cost_usd": 10000, "delay_cost_usd": 6000,
              "setup_cost_usd": 12000, "discount_rate": 0.12},
    "base": {},
    "best": {"share_sessions_affected_critical": 0.002, "share_releases_needing_extra": 0.40,
             "decision_realization": 0.9, "cycle_cost_usd": 6000, "delay_cost_usd": 4000,
             "setup_cost_usd": 5000, "discount_rate": 0.08},
}
rows = []
for name, o in scen.items():
    r = run(o)
    rows.append({"scenario": name, "NPV": round(r["npv"]), "ROI_%": round(r["roi"] * 100),
                 "BCR": round(r["bcr"], 2),
                 "payback_years": round(r["payback_years"], 2) if r["payback_years"] is not None else "none",
                 "RaR_avoided_per_year": round(r["rar_avoided_yr"])})
sc = pd.DataFrame(rows); sc.to_csv(BASE / "results" / "scenarios.csv", index=False)
print("SCENARIOS\n", sc.to_string(index=False), "\n")

# ---------------- 3. Sensitivity (tornado): each input -30% / +30% ----------------
# NOTE: share_sessions_affected x p_trigger x abandonment_rate x outage_hours are multiplied together,
# so they all have the SAME effect on NPV. The tornado shows them as ONE lever (the share of sessions).
drivers = ["share_sessions_affected_critical",
           "share_releases_needing_extra", "decision_realization", "cycle_cost_usd", "delay_cost_usd",
           "setup_cost_usd", "analyst_cost_per_release_usd", "discount_rate", "post_release_multiplier"]
src = {**ECON, **FIN}
caps = {"p_trigger": 1.0, "abandonment_rate": 1.0, "decision_realization": 1.0,
        "share_releases_needing_extra": 1.0}
rows = []
for d in drivers:
    lo = run({d: src[d] * 0.7})["npv"]
    hi = run({d: min(src[d] * 1.3, caps.get(d, 1e18))})["npv"]
    rows.append({"driver": d, "base_value": src[d], "npv_at_-30%": round(lo), "npv_at_+30%": round(hi),
                 "swing": round(abs(hi - lo))})
tor = pd.DataFrame(rows).sort_values("swing", ascending=False)
tor.to_csv(BASE / "results" / "sensitivity.csv", index=False)
print("SENSITIVITY (NPV when each input moves -30% / +30%)\n", tor.to_string(index=False), "\n")

# ---------------- 4. Break-even values (NPV = 0) ----------------
print("BREAK-EVEN VALUES (the input value at which NPV = 0)")
be_rows = []
equiv = ["share_sessions_affected_critical", "p_trigger", "abandonment_rate"]  # equivalent levers
for d in equiv:
    base_v = src[d]
    f = lambda x, d=d: run({d: x})["npv"]
    grid = np.linspace(base_v * 0.01, min(base_v * 4, caps.get(d, 1e18)), 400)
    vals = [f(x) for x in grid]
    root = None
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] < 0:
            root = brentq(f, grid[i], grid[i + 1]); break
    msg = f"{root:.5g}" if root is not None else "none in tested range (NPV keeps its sign)"
    be_rows.append({"driver": d, "base_value": base_v, "break_even_value": msg})
    print(f"  {d}: base {base_v:.5g}  ->  break-even {msg}")
pd.DataFrame(be_rows).to_csv(BASE / "results" / "break_even.csv", index=False)

# ---------------- 5. Charts ----------------
t = tor.sort_values("swing")
plt.figure(figsize=(8.5, 5))
base_npv = b["npv"]
plt.barh(t["driver"], (t["npv_at_-30%"] - base_npv) / 1000, color="#c0392b", label="-30%")
plt.barh(t["driver"], (t["npv_at_+30%"] - base_npv) / 1000, color="#2e8b57", label="+30%")
plt.axvline(0, color="black", lw=0.8)
plt.title(f"NPV sensitivity (base NPV {base_npv:,.0f} USD)")
plt.yticks(range(len(t)), [("revenue loss per escape (share x trigger x abandon x hours)" if x=="share_sessions_affected_critical" else x) for x in t["driver"]], fontsize=8)
plt.xlabel("Change in NPV (USD thousands)"); plt.legend(); plt.tight_layout()
plt.savefig(BASE / "results" / "tornado.png", dpi=200)

plt.figure(figsize=(7.5, 4))
plt.plot(cf["year"], cf["cumulative_net"] / 1000, marker="o")
plt.axhline(0, color="gray", ls="--")
plt.title("Cumulative net cash flow (payback)")
plt.xlabel("Year"); plt.ylabel("USD thousands"); plt.xticks(cf["year"]); plt.tight_layout()
plt.savefig(BASE / "results" / "cumulative_cash_flow.png", dpi=200)
print("\nSaved results/tornado.png and results/cumulative_cash_flow.png")
