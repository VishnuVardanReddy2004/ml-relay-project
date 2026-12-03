
import asyncio
import csv
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:8001/v1/chat/completions"
OUTPUT_FILE = Path("results/results.csv")

FIELDS = [
    "request_id",
    "scenario",
    "source",
    "start_time",
    "first_token_ms",
    "total_ms",
    "status",
    "retries",
    "tokens_in",
    "tokens_out",
    "retrieval_setting",
    "answer_grade",
]


async def send_request(client, scenario, delay, scheduled_start):
    await asyncio.sleep(delay)

    request_id = str(uuid.uuid4())
    start_time = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()

    first_token_ms = ""
    status = "ok"

    payload = {
        "model": "standin-model",
        "messages": [
            {
                "role": "user",
                "content": f"Load test request {request_id}"
            }
        ],
        "stream": True,
    }

    try:
        async with client.stream(
            "POST",
            BASE_URL,
            json=payload,
            timeout=120.0,
        ) as response:

            if response.status_code == 429:
                status = "rate_limited"

            elif response.status_code >= 500:
                status = "error"

            elif response.status_code != 200:
                status = "error"

            else:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue

                    content = line[5:].strip()

                    if content == "[DONE]":
                        break

                    if not content:
                        continue

                    try:
                        event = json.loads(content)
                        choices = event.get("choices", [])
                        delta = choices[0].get("delta", {}) if choices else {}
                        text = delta.get("content", "")

                        if text and first_token_ms == "":
                            first_token_ms = round(
                                (time.perf_counter() - started) * 1000,
                                2,
                            )
                    except (json.JSONDecodeError, IndexError, AttributeError):
                        continue

    except httpx.TimeoutException:
        status = "timeout"

    except httpx.RequestError:
        status = "error"

    total_ms = round(
        (time.perf_counter() - started) * 1000,
        2,
    )

    return {
        "request_id": request_id,
        "scenario": scenario,
        "source": "stand-in",
        "start_time": start_time,
        "first_token_ms": first_token_ms,
        "total_ms": total_ms,
        "status": status,
        "retries": 0,
        "tokens_in": "",
        "tokens_out": "",
        "retrieval_setting": "not_applicable_standin",
        "answer_grade": "",
    }


async def run_scenario(client, name, request_count, interval):
    print(f"\nStarting scenario: {name}")
    print(f"Requests: {request_count}, interval: {interval}s")

    scheduled_start = time.perf_counter()

    tasks = [
        send_request(
            client,
            name,
            i * interval,
            scheduled_start,
        )
        for i in range(request_count)
    ]

    rows = await asyncio.gather(*tasks)

    for row in rows:
        print(
            f"{row['status']:12} "
            f"total={row['total_ms']} ms "
            f"TTFT={row['first_token_ms']}"
        )

    return rows


async def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []

    async with httpx.AsyncClient() as client:

        rows = await run_scenario(
            client,
            "steady",
            request_count=6,
            interval=7,
        )
        all_rows.extend(rows)

        print("\nWaiting 65 seconds for the RPM window to reset...")
        await asyncio.sleep(65)

        rows = await run_scenario(
            client,
            "burst",
            request_count=12,
            interval=0,
        )
        all_rows.extend(rows)

        print("\nWaiting 65 seconds for the RPM window to reset...")
        await asyncio.sleep(65)

        rows = await run_scenario(
            client,
            "sustained_overload",
            request_count=15,
            interval=2,
        )
        all_rows.extend(rows)

    file_exists = OUTPUT_FILE.exists()

    with OUTPUT_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if not file_exists or OUTPUT_FILE.stat().st_size == 0:
            writer.writeheader()

        writer.writerows(all_rows)

    print("\nAll scenarios completed.")
    print(f"Recorded {len(all_rows)} requests.")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
