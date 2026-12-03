import pandas as pd

d = pd.read_csv("results/results.csv")

required = [
    "request_id", "scenario", "source", "start_time",
    "first_token_ms", "total_ms", "status", "retries",
    "tokens_in", "tokens_out", "retrieval_setting", "answer_grade"
]

print("Exact columns:", list(d.columns) == required)
print("Total records:", len(d))
print("Duplicate request IDs:", d["request_id"].duplicated().sum())
print("\nScenarios:")
print(d["scenario"].value_counts().to_string())
print("\nSources:")
print(d["source"].value_counts().to_string())
print("\nStatuses:")
print(d["status"].value_counts().to_string())
print("\nMissing values:")
print(d[required].isna().sum().to_string())
