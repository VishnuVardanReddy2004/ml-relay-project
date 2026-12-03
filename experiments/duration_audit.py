import pandas as pd

d = pd.read_csv("results/results.csv")
d["start_time"] = pd.to_datetime(d["start_time"], errors="coerce", utc=True)

for scenario, g in d.groupby("scenario"):
    times = g["start_time"].dropna().sort_values()
    print("\nScenario:", scenario)
    print("Requests:", len(g))

    if len(times) >= 2:
        duration = (times.iloc[-1] - times.iloc[0]).total_seconds()
        rate = ((len(times) - 1) / duration * 60) if duration > 0 else 0
        print("First-to-last duration (seconds):", round(duration, 2))
        print("Offered rate (requests/min):", round(rate, 2))
    else:
        print("Duration/rate: not measurable")
