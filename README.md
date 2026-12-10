# BIS-TD-45-EC: Defect Prediction and Release Readiness
E-commerce platform (Amazon-scale case) | Course BIS 602 | Decision makers: CFO and Head of Digital

**Question:** when is the expected cost of releasing now lower than the cost of another test cycle?
**Answer in this model:** test one more week for the current release, and adopt the process (3-year NPV 63,066 USD).
All monetary figures are teaching assumptions unless marked *sourced* in `assumption_register.csv`.

## Folder layout
```
BIS-TD-45-EC/
  data/        kc1.csv cm1.csv pc1.csv (NASA), musa_sys1.csv, musa_sys1_exec.csv (Musa SYS1)
  results/     created by the scripts (CSV tables and PNG charts)
  inputs.py    ALL assumptions (inputs are separate from logic)
  model.py     shared economic functions
  02_predictor.py, 02b_threshold_sweep.py, 02c_plot.py   Step 4: KC1 defect predictor
  01_curve.py  Step 3: defect discovery curve and forecast
  03_readiness.py  Step 5: exit criteria and readiness score
  04_emv.py    Step 6: cost model and EMV (Monte Carlo)
  05_finance.py    Step 7: NPV, ROI, payback, scenarios, sensitivity, break-even
  app.py       interactive dashboard (Streamlit)
```

## Requirements
Python 3.10+ and: `pip install pandas numpy scipy matplotlib scikit-learn streamlit`

## How to run (in this order)
```
python 02b_threshold_sweep.py
python 01_curve.py
python 03_readiness.py
python 04_emv.py
python 05_finance.py
python -m streamlit run app.py
```
Results are reproducible (random seed 42).

## Data
| Part | Source |
|---|---|
| Defect discovery curve | Musa SYS1, 136 failures (NRC report, hand-transcribed from a scan) |
| Defect predictor | NASA MDP KC1, 2,109 modules (15.5% defective) |
| Revenue per hour | Amazon FY2025 North America net sales, 426.3 billion USD |
| Abandonment rate | Baymard Institute average, 70.22% (proxy) |

## Self-checks built into the scripts
Confusion-matrix totals equal the test size; weights sum to 100; severity mix sums to 1; Monte Carlo mean matches the analytic EMV within 3%; PV(benefits) - PV(costs) equals NPV; failure count equals 136.

## Limitations
Amazon publishes no defect data, so economics (Amazon, Baymard) and defect behaviour (Musa, NASA) come from different sources. Musa data is from the 1970s and was transcribed by hand. KC1 labels flag modules, not defect counts. Forecasts are weak beyond one or two weeks and before about 80 failures. Severity mix, trigger probability, test costs and the share of releases needing extra testing are illustrative. ROI percentages are large because the investment is small relative to Amazon-scale losses.
