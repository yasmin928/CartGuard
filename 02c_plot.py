import pandas as pd
import matplotlib.pyplot as plt

res = pd.read_csv("results/threshold_sweep.csv")
best = res.loc[res["total_cost"].idxmin()]

plt.figure(figsize=(8, 4.5))
plt.plot(res["threshold"], res["total_cost"] / 1000, marker="o")
plt.axhline(489, linestyle="--", color="red", label="No testing (489k)")
plt.scatter(best["threshold"], best["total_cost"] / 1000, s=120, color="green",
            zorder=5, label=f"Cheapest: threshold {best['threshold']}")
plt.title("KC1: total cost vs. flagging threshold (illustrative costs)")
plt.xlabel("Probability threshold for flagging a module")
plt.ylabel("Total cost (USD thousands)")
plt.legend()
plt.tight_layout()
plt.savefig("results/cost_vs_threshold.png", dpi=200)
print("Saved results/cost_vs_threshold.png")