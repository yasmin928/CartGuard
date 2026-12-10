# CartGuard: release-readiness and defect-risk decision tool (BIS-TD-45-EC)
E-commerce platform (Amazon-scale case) | Course BIS 602 | Decision makers: CFO and Head of Digital

**Question:** when is the expected cost of releasing now lower than the cost of another test cycle?
**Answer:** test one more week for the current release (EMV 13,465 vs 21,535 USD); adopt the process (3-year NPV 63,066 USD).
Monetary figures are teaching assumptions unless marked *sourced* in `BIS-TD-45-EC_assumption_register.csv`.

## Run
```
pip install pandas numpy scipy matplotlib scikit-learn streamlit
python BIS-TD-45-EC_run_all.py                  # runs every step, then the self-checks
python -m streamlit run BIS-TD-45-EC_app.py     # interactive dashboard
```
Results are reproducible (seed 42). `results/self_checks.csv` shows PASS or FAIL for each check; `results/traceability.csv` links every reported number to its source file and script.

## Files
| File | Purpose |
|---|---|
| `BIS-TD-45-EC_run_all.py` | entry point: pipeline + self-checks + traceability |
| `BIS-TD-45-EC_app.py` | Streamlit dashboard (assumption sliders, decision, business case, sensitivity, checks) |
| `inputs.py` | all assumptions, kept apart from the logic |
| `model.py` | shared economic functions (library module) |
| `02b_threshold_sweep.py`, `01_curve.py`, `03_readiness.py`, `04_emv.py`, `05_finance.py` | pipeline steps |
| `data/` | NASA KC1/CM1/PC1, Musa SYS1 (`musa_sys1.csv`, `musa_sys1_exec.csv`) |
| `results/` | tables and charts created by the scripts |

## Data
Musa SYS1 (136 failures, NRC report, hand-transcribed from a scan) for the defect curve; NASA KC1 (2,109 modules) for the predictor; Amazon FY2025 North America net sales (426.3 billion USD) and the Baymard average cart-abandonment rate (70.22%, proxy) for the economics.

## Limitations
Amazon publishes no defect data, so economics and defect behaviour come from different sources. Musa data is from the 1970s and hand-transcribed. KC1 labels flag modules, not defect counts. Forecasts are weak beyond one or two weeks and before about 80 failures. Severity mix, trigger probability, test costs and the share of releases needing extra testing are illustrative. ROI percentages are large because the investment is small relative to Amazon-scale losses.
