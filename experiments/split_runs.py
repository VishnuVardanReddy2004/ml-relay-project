import pandas as pd

d = pd.read_csv("results/results.csv")
d["start_time"] = pd.to_datetime(d["start_time"], errors="coerce", utc=True)

thresholds = {
    "steady": 20,
    "burst": 5,
    "sustained_overload": 10,
}

for scenario, g in d.groupby("scenario"):
    print("\nScenario:", scenario)

    if scenario == "baseline":
        print("Uncontrolled real-service requests; duration/rate not comparable.")
        continue

    g = g.dropna(subset=["start_time"]).sort_values("start_time").copy()
    threshold = thresholds.get(scenario, 60)

    g["gap"] = g["start_time"].diff().dt.total_seconds()
    g["run"] = (g["gap"].fillna(0) > threshold).cumsum()

    for run_id, r in g.groupby("run"):
        times = r["start_time"]
        duration = (times.iloc[-1] - times.iloc[0]).total_seconds()
        count = len(r)
        rate = ((count - 1) / duration * 60) if duration > 0 else "simultaneous"

        print(
            "Run", int(run_id) + 1,
            "| Requests:", count,
            "| Duration:", round(duration, 2), "seconds",
            "| Offered rate:", round(rate, 2) if isinstance(rate, float) else rate
        )
