
import asyncio
import csv
import os
import time
import uuid
from datetime import datetime, timezone

import httpx

URL = "http://127.0.0.1:8001/v1/chat/completions"
REQUEST_COUNT = 8
MAX_RETRIES = 2

# Keep the same eight-request burst for each retry strategy.
STRATEGIES = [
    {"name": "no_retry", "retry_delay": None},
    {"name": "immediate_retry", "retry_delay": 0.05},
    {"name": "delayed_retry", "retry_delay": 3.0},
]


async def send_attempt(client, strategy, logical_id, attempt_number):
    payload = {
        "model": "stand-in-model",
        "messages": [
            {
                "role": "user",
                "content": f"Retry experiment request {logical_id}"
            }
        ],
        "stream": True
    }

    started = time.perf_counter()
    status_code = None
    status = "error"
    error_detail = ""

    try:
        response = await client.post(URL, json=payload)
        status_code = response.status_code
        error_detail = response.text if status_code != 200 else ""

        if status_code == 200:
            status = "success"
        elif status_code == 429:
            status = "rate_limited"
        else:
            status = "server_error"

    except httpx.TimeoutException:
        status = "timeout"
    except httpx.RequestError:
        status = "connection_error"

    elapsed_ms = (time.perf_counter() - started) * 1000

    return {
        "strategy": strategy,
        "logical_request_id": logical_id,
        "attempt_number": attempt_number,
       "status": status,
    "http_status": status_code,
    "error_detail": error_detail,
    "attempt_ms": round(elapsed_ms, 2),
    "timestamp": datetime.now(timezone.utc).isoformat()
    }


async def run_logical_request(client, strategy, logical_id, retry_delay):
    request_started = time.perf_counter()
    attempts = []

    for attempt_number in range(1, MAX_RETRIES + 2):
        result = await send_attempt(
            client, strategy, logical_id, attempt_number
        )
        attempts.append(result)

        if result["status"] == "success":
            break

        # Retry only rate-limit responses.
        if result["status"] != "rate_limited":
            break

        if attempt_number > MAX_RETRIES or retry_delay is None:
            break

        await asyncio.sleep(retry_delay)

    total_ms = (time.perf_counter() - request_started) * 1000
    final_status = attempts[-1]["status"]

    return attempts, {
        "strategy": strategy,
        "logical_request_id": logical_id,
        "final_status": final_status,
        "attempts": len(attempts),
        "retries": len(attempts) - 1,
        "total_ms": round(total_ms, 2)
    }


async def run_strategy(client, strategy_name, retry_delay):
    tasks = []

    for number in range(1, REQUEST_COUNT + 1):
        logical_id = f"{strategy_name}_{number}_{uuid.uuid4().hex[:8]}"
        tasks.append(
            run_logical_request(
                client, strategy_name, logical_id, retry_delay
            )
        )

    return await asyncio.gather(*tasks)


async def main():
    os.makedirs("results", exist_ok=True)

    all_attempts = []
    all_summaries = []

    timeout = httpx.Timeout(30.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        for strategy in STRATEGIES:
            print(f"\nRunning strategy: {strategy['name']}")

            results = await run_strategy(
                client,
                strategy["name"],
                strategy["retry_delay"]
            )

            for attempts, summary in results:
                all_attempts.extend(attempts)
                all_summaries.append(summary)

            print("Completed:", strategy["name"])

            # Allow the stand-in to become idle before the next burst.
            await asyncio.sleep(1)

    attempts_path = "results/retry_comparison_attempts.csv"
    summary_path = "results/retry_comparison_summary.csv"

    attempt_fields = [
    "strategy",
    "logical_request_id",
    "attempt_number",
    "status",
    "http_status",
    "error_detail",
    "attempt_ms",
    "timestamp"
]

    summary_fields = [
        "strategy",
        "logical_request_id",
        "final_status",
        "attempts",
        "retries",
        "total_ms"
    ]

    with open(attempts_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=attempt_fields)
        writer.writeheader()
        writer.writerows(all_attempts)

    with open(summary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(all_summaries)

    print("\nRetry experiment finished.")
    print("Raw attempts:", attempts_path)
    print("Logical request summary:", summary_path)

    print("\nStrategy results:")
    for strategy in STRATEGIES:
        name = strategy["name"]
        rows = [r for r in all_summaries if r["strategy"] == name]
        successes = sum(r["final_status"] == "success" for r in rows)
        limited = sum(r["final_status"] == "rate_limited" for r in rows)
        retries = sum(r["retries"] for r in rows)

        print(
            f"{name}: {successes}/{len(rows)} succeeded, "
            f"{limited} finally rate-limited, "
            f"{retries} retries used"
        )


if __name__ == "__main__":
    asyncio.run(main())
