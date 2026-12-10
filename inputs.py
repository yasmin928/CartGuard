"""All assumptions in ONE place (inputs separate from logic).
source = 'sourced' (real data / report) or 'illustrative' (teaching assumption)."""

# ---------------- Step 5: exit criteria ----------------
# metric, comparison, limit, weight (weights sum to 100)
EXIT_CRITERIA = [
    ("open_critical_defects",    "<=", 0,    30),
    ("expected_new_defects_1wk", "<=", 3,    25),   # Step 6 computes the break-even value
    ("test_pass_rate_pct",       ">=", 95,   20),
    ("last_week_discovery",      "<=", 3,    15),
    ("predictor_recall",         ">=", 0.80, 10),
]
READY_SCORE_MIN = 80
STATE_ILLUSTRATIVE = {
    "open_critical_defects": 1,     # illustrative
    "test_pass_rate_pct": 96.0,     # illustrative
}

# ---------------- Step 6: economic inputs (USD) ----------------
ECON = {
    # SOURCED: Amazon FY2025 North America net sales 426.3 B USD / 8,760 hours
    "revenue_per_hour_usd": 426_300_000_000 / 8760,
    # SOURCED PROXY: Baymard average cart-abandonment rate (general, not after-failure)
    "abandonment_rate": 0.7022,
    # ILLUSTRATIVE (no public data exists for these):
    "share_sessions_affected_critical": 0.001,   # 0.1% of sessions hit by a critical defect
    "outage_hours_critical": 2.0,                # hours to resolve a triggered critical defect
    "severity_mix": {"critical": 0.10, "major": 0.30, "minor": 0.60},
    "major_loss_ratio": 0.20,                    # a major defect loses 20% of a critical one
    "p_trigger": 0.50,                           # chance an escaped defect is triggered by users
    "fix_cost_in_test_usd": 150,
    "post_release_multiplier": 10,               # fix after release costs 10x
    "cycle_cost_usd": 8000,                      # one extra test week
    "delay_cost_usd": 5000,                      # one week of delayed release
    "n_sims": 100_000,
    "seed": 42,
}

# ---------------- Step 7: financial inputs (3-year business case) ----------------
FIN = {
    "horizon_years": 3,                       # given by the project brief
    "discount_rate": 0.10,                    # illustrative
    "releases_per_year": 12,                  # illustrative
    "share_releases_needing_extra": 0.25,     # illustrative: releases where the model says "test more"
    "max_extra_weeks": 2,                     # conservative cap (forecast is weak beyond 1-2 weeks)
    "decision_realization": 0.80,             # illustrative: share of the forecast benefit actually realised
    "setup_cost_usd": 6000,                   # illustrative: modelling + tooling effort (one-off)
    "tooling_per_year_usd": 2000,             # illustrative: tooling / hosting
    "analyst_cost_per_release_usd": 500,      # illustrative: ~5 analyst hours per release
}
