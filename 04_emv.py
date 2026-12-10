"""Step 6 - Cost model and EMV: release now vs. test more weeks."""
import os
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from inputs import ECON as E

BASE = pathlib.Path(__file__).parent
os.makedirs(BASE / "results", exist_ok=True)

# ---- 1. Cost of ONE escaped defect (this is where Amazon + Baymard enter) ----
loss_critical = (E["revenue_per_hour_usd"] * E["share_sessions_affected_critical"]
                 * E["outage_hours_critical"] * E["abandonment_rate"])
loss_by_sev = {"critical": loss_critical,
               "major": loss_critical * E["major_loss_ratio"],
               "minor": 0.0}
mix = E["severity_mix"]
assert abs(sum(mix.values()) - 1) < 1e-9                       # self-check
exp_loss_per_escape = E["p_trigger"] * sum(mix[s] * loss_by_sev[s] for s in mix)
fix_test = E["fix_cost_in_test_usd"]
fix_post = fix_test * E["post_release_multiplier"]
net_value_per_defect_caught = exp_loss_per_escape + (fix_post - fix_test)   # value of catching 1 defect
week_cost = E["cycle_cost_usd"] + E["delay_cost_usd"]

print("COST OF ONE ESCAPED DEFECT")
print(f"  revenue per hour (Amazon NA)       : {E['revenue_per_hour_usd']:,.0f}")
print(f"  loss if the defect is critical      : {loss_critical:,.0f}")
print(f"  expected lost revenue per escape    : {exp_loss_per_escape:,.0f}")
print(f"  + extra fix cost after release      : {fix_post - fix_test:,.0f}")
print(f"  = value of catching one defect      : {net_value_per_defect_caught:,.0f}")
print(f"  cost of one more test week          : {week_cost:,.0f}\n")

# ---- 2. Marginal analysis: is each extra test week worth it? ----
fc = pd.read_csv(BASE / "results" / "forecast_next_cycles.csv")
cum = fc["expected_new_defects"].to_numpy(float)
marg = np.diff(np.concatenate([[0.0], cum]))
tbl = pd.DataFrame({"extra_week": fc["extra_test_weeks"], "defects_caught": marg.round(2)})
tbl["value_of_week"] = (marg * net_value_per_defect_caught).round(0)
tbl["cost_of_week"] = week_cost
tbl["net_value"] = (tbl["value_of_week"] - tbl["cost_of_week"]).round(0)
tbl.to_csv(BASE / "results" / "marginal_weeks.csv", index=False)
print("MARGINAL VALUE OF EACH EXTRA TEST WEEK")
print(tbl.to_string(index=False))
positive = (tbl["net_value"] > 0).to_numpy()
k_opt = int(np.argmin(positive)) if not positive.all() else len(positive)
total_gain = float(tbl["net_value"].iloc[:k_opt].sum())
print(f"\nOptimal number of extra weeks: {k_opt}  (net gain vs releasing now: {total_gain:,.0f})\n")

# ---- 3. Break-even values ----
lam1 = float(marg[0])
n_star = week_cost / net_value_per_defect_caught
print("BREAK-EVEN")
print(f"  expected defects found by week 1 : {lam1:.2f}")
print(f"  break-even defects per week      : {n_star:.2f}  -> new exit criterion: <= {n_star:.1f}")
need_net = week_cost / lam1
need_loss = need_net - (fix_post - fix_test)
share_star = E["share_sessions_affected_critical"] * need_loss / exp_loss_per_escape
print(f"  release now wins if sessions affected by a critical defect < {share_star*100:.3f}% (base {E['share_sessions_affected_critical']*100:.2f}%)\n")

# ---- 4. EMV: release now (A) vs test 1 more week (B), Monte Carlo ----
rng = np.random.default_rng(E["seed"])
M = E["n_sims"]
X = rng.poisson(lam1, M)                                  # defects that exist in the next week
sev_names = list(mix); sev_p = [mix[s] for s in sev_names]
sev_loss = np.array([loss_by_sev[s] for s in sev_names])
costA = np.zeros(M)
for i, x in enumerate(X):                                 # simulate each defect
    if x:
        sev = rng.choice(len(sev_names), size=x, p=sev_p)
        trig = rng.random(x) < E["p_trigger"]
        costA[i] = (sev_loss[sev] * trig).sum() + x * fix_post
costB = week_cost + X * fix_test
emvA, emvB = costA.mean(), costB.mean()
analyticA = lam1 * (exp_loss_per_escape + fix_post)
assert abs(emvA - analyticA) / analyticA < 0.03          # self-check: MC ~ analytic
p_A_worse = float((costA > costB).mean())
print("EMV COMPARISON (expected cost, USD)")
print(f"  A) Release now          : {emvA:,.0f}   (95th percentile {np.percentile(costA, 95):,.0f})")
print(f"  B) Test 1 more week     : {emvB:,.0f}   (95th percentile {np.percentile(costB, 95):,.0f})")
print(f"  EMV advantage of B      : {emvA - emvB:,.0f}")
print(f"  P(release-now costs more than testing): {p_A_worse*100:.1f}%")
print("  Self-check passed: Monte Carlo mean matches the analytic EMV.")
print("\nRECOMMENDATION:", "TEST ONE MORE WEEK (do not release now)" if emvB < emvA else "RELEASE NOW")

pd.DataFrame([{"option": "A release now", "EMV": round(emvA), "P95": round(np.percentile(costA, 95))},
              {"option": "B test 1 more week", "EMV": round(emvB), "P95": round(np.percentile(costB, 95))}]
             ).to_csv(BASE / "results" / "emv_comparison.csv", index=False)

# ---- 5. Chart ----
plt.figure(figsize=(8, 4.4))
cols = ["#2e8b57" if v > 0 else "#c0392b" for v in tbl["net_value"]]
plt.bar(tbl["extra_week"], tbl["net_value"] / 1000, color=cols)
plt.axhline(0, color="black", lw=0.8)
plt.title("Net value of each extra test week (USD thousands, illustrative costs)")
plt.xlabel("Extra test week"); plt.ylabel("Value of defects caught minus week cost")
plt.xticks(tbl["extra_week"]); plt.tight_layout()
plt.savefig(BASE / "results" / "marginal_week_value.png", dpi=200)
print("Saved results/marginal_week_value.png")
