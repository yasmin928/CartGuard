import os
import pandas as pd

print("Files in data/:", os.listdir("data"), "\n")

for f in os.listdir("data"):
    if f.lower().endswith(".csv"):
        df = pd.read_csv(os.path.join("data", f))
        print("=" * 50)
        print(f, "-> rows, columns:", df.shape)
        print("Columns:", list(df.columns))
        last = df.columns[-1]
        print("Label column (last):", last)
        print(df[last].value_counts(dropna=False))
        print("Missing values:", int(df.isna().sum().sum()))