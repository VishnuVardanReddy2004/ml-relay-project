import pandas as pd
from pathlib import Path

main = Path("results/results.csv")
backup = Path("results/results_before_quota_merge.csv")

if not backup.exists():
    raise FileNotFoundError("Backup missing. Merge stopped.")

df = pd.read_csv(main)
new_rows = []

for filename in ["results/halved_rpm_requests.csv", "results/daily_budget_requests.csv"]:
    extra = pd.read_csv(filename)

    for _, r in extra.iterrows():
        new_rows.append({
            "request_id": f"{r['scenario']}-{int(r['request_id']):02d}",
            "scenario": r["scenario"],
            "source": "stand-in",
            "start_time": r["start_time"],
            "first_token_ms": None,
            "total_ms": r["total_ms"],
            "status": "ok" if int(r["status"]) == 200 else "rate_limited",
            "retries": 0,
            "tokens_in": None,
            "tokens_out": None,
            "retrieval_setting": "not_applicable",
            "answer_grade": None
        })

extra_df = pd.DataFrame(new_rows, columns=df.columns)

if extra_df["request_id"].duplicated().any() or set(extra_df["request_id"]) & set(df["request_id"]):
    raise ValueError("Duplicate IDs found. Merge stopped.")

merged = pd.concat([df, extra_df], ignore_index=True)
merged.to_csv(main, index=False)

print("Merge successful.")
print("Total rows:", len(merged))
print(merged.groupby(["scenario", "status"]).size().to_string())
