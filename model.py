"""Shared economic functions (used by 05_finance.py)."""
import numpy as np

def econ_values(E):
    """Return (expected lost revenue per escaped defect, value of catching one defect, cost of one extra week)."""
    loss_c = (E["revenue_per_hour_usd"] * E["share_sessions_affected_critical"]
              * E["outage_hours_critical"] * E["abandonment_rate"])
    mix = E["severity_mix"]
    loss = {"critical": loss_c, "major": loss_c * E["major_loss_ratio"], "minor": 0.0}
    exp_loss = E["p_trigger"] * sum(mix[s] * loss[s] for s in mix)
    fix_test = E["fix_cost_in_test_usd"]
    fix_post = fix_test * E["post_release_multiplier"]
    net_per_defect = exp_loss + (fix_post - fix_test)
    week_cost = E["cycle_cost_usd"] + E["delay_cost_usd"]
    return exp_loss, net_per_defect, week_cost

def business_case(E, F, marg):
    """3-year cash flows and metrics. marg = expected defects caught by each extra test week."""
    exp_loss, nv, wc = econ_values(E)
    gain, caught = 0.0, 0.0
    for w in range(F["max_extra_weeks"]):            # test week by week while it pays
        net_w = marg[w] * nv - wc
        if net_w <= 0:
            break
        gain += net_w
        caught += marg[w]
    n_rel = F["releases_per_year"] * F["share_releases_needing_extra"]
    benefit_yr = n_rel * gain * F["decision_realization"]
    rar_avoided_yr = n_rel * caught * exp_loss * F["decision_realization"]   # revenue-at-risk avoided
    cost_yr = F["releases_per_year"] * F["analyst_cost_per_release_usd"] + F["tooling_per_year_usd"]
    T, r = F["horizon_years"], F["discount_rate"]
    years = np.arange(0, T + 1)
    benefit = np.array([0.0] + [benefit_yr] * T)
    cost = np.array([F["setup_cost_usd"]] + [cost_yr] * T)
    net = benefit - cost
    df = 1 / (1 + r) ** years
    pv_b, pv_c = (benefit * df).sum(), (cost * df).sum()
    npv = float((net * df).sum())
    cum = np.cumsum(net)
    payback = None
    for t in range(1, T + 1):                         # undiscounted, linear within the year
        if cum[t] >= 0:
            payback = (t - 1) + (-cum[t - 1]) / net[t]
            break
    return {"npv": npv, "roi": (pv_b - pv_c) / pv_c, "bcr": pv_b / pv_c, "payback_years": payback,
            "pv_benefits": float(pv_b), "pv_costs": float(pv_c), "benefit_yr": benefit_yr,
            "cost_yr": cost_yr, "rar_avoided_yr": rar_avoided_yr, "years": years,
            "benefit": benefit, "cost": cost, "net": net, "df": df, "cum_net": cum}
