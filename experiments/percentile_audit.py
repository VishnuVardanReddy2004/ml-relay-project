import pandas as pd

d = pd.read_csv("results/results.csv")

for scenario, g in d.groupby("scenario"):
    ok = g[g.status == "ok"]
    print("\n", scenario)
    for col in ["first_token_ms", "total_ms"]:
        x = ok[col].dropna()
        if len(x):
            print(col, "count:", len(x),
                  "P50:", round(x.quantile(.50), 2),
                  "P95:", round(x.quantile(.95), 2),
                  "P99:", round(x.quantile(.99), 2))
        else:
            print(col, "not measured")
