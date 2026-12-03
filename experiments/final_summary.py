import pandas as pd

d = pd.read_csv("results/results.csv")

print("--- FINAL SCENARIO SUMMARY ---")

for scenario, g in d.groupby("scenario"):
    ok = g[g["status"] == "ok"]
    n = len(g)

    success = (g["status"] == "ok").sum()
    limited = (g["status"] == "rate_limited").sum()
    failed = g["status"].isin(["error", "timeout"]).sum()

    print("\nScenario:", scenario)
    print("Requests:", n)
    print("Success %:", round(success / n * 100, 1))
    print("Rate-limited %:", round(limited / n * 100, 1))
    print("Failed %:", round(failed / n * 100, 1))
    print("Average retries:", round(g["retries"].mean(), 2))

    if ok["first_token_ms"].notna().any():
        print("TTFT P50:", round(ok["first_token_ms"].dropna().quantile(0.50), 2))
        print("TTFT P95:", round(ok["first_token_ms"].dropna().quantile(0.95), 2))
    else:
        print("TTFT: not measured")

    print("Total P50:", round(ok["total_ms"].quantile(0.50), 2))
    print("Total P95:", round(ok["total_ms"].quantile(0.95), 2))
