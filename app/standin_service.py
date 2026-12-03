
import asyncio
import json
import os
import random
import time
import uuid
from collections import deque

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="The Relay Stand-in Model Service")

# Configurable simulation settings
BASE_DELAY = float(os.getenv("STANDIN_BASE_DELAY", "0.5"))
MAX_RPM = int(os.getenv("STANDIN_MAX_RPM", "30"))
MAX_RPD = int(os.getenv("STANDIN_MAX_RPD", "1000"))
MAX_CONCURRENT = int(os.getenv("STANDIN_MAX_CONCURRENT", "5"))
FAILURE_RATE = float(os.getenv("STANDIN_FAILURE_RATE", "0.02"))
SLOWDOWN_AFTER = int(os.getenv("STANDIN_SLOWDOWN_AFTER", "3"))

request_times = deque()
daily_request_times = deque()
active_requests = 0
request_lock = asyncio.Lock()


class ChatRequest(BaseModel):
    model: str = "standin-model"
    messages: list
    stream: bool = False


def create_answer(messages):
    question = ""

    if messages:
        question = str(messages[-1].get("content", ""))

    return (
        "This is a simulated stand-in model response. "
        "The service received your request successfully. "
        f"Your question was: {question}"
    )


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "stand-in",
        "active_requests": active_requests
    }


@app.get("/metrics")
async def metrics():
    return {
        "active_requests": active_requests,
        "requests_in_last_minute": len(request_times),
        "max_rpm": MAX_RPM,
        "max_concurrent": MAX_CONCURRENT
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    global active_requests

    now = time.monotonic()

    async with request_lock:
        # Remove requests older than 60 seconds
        while request_times and now - request_times[0] > 60:
            request_times.popleft()
        # Remove requests older than 24 hours
        while daily_request_times and now - daily_request_times[0] > 86400:
            daily_request_times.popleft()

        # Simulate daily request limit
        if len(daily_request_times) >= MAX_RPD:
            raise HTTPException(
                status_code=429,
                detail="Daily request limit exceeded. Please retry after the daily window resets."
            )    

        # Simulate RPM rate limiting
        if len(request_times) >= MAX_RPM:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please retry later."
            )

        # Simulate concurrency limit
        if active_requests >= MAX_CONCURRENT:
            raise HTTPException(
                status_code=429,
                detail="Concurrent request limit exceeded."
            )

        request_times.append(now)
        daily_request_times.append(now)
        active_requests += 1
        current_load = active_requests

    # Simulate occasional server failures
    if random.random() < FAILURE_RATE:
        async with request_lock:
            active_requests -= 1

        raise HTTPException(
            status_code=503,
            detail="Simulated temporary model service failure."
        )

    # Increase latency under load
    slowdown = max(0, current_load - SLOWDOWN_AFTER) * BASE_DELAY
    simulated_delay = BASE_DELAY + slowdown

    answer = create_answer(request.messages)
    response_id = "standin-" + str(uuid.uuid4())

    async def release_request():
        global active_requests
        async with request_lock:
            active_requests -= 1

    if request.stream:

        async def generate():
            try:
                await asyncio.sleep(simulated_delay)

                words = answer.split()

                for index, word in enumerate(words):
                    chunk = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "content": word + " "
                            },
                            "finish_reason": None
                        }]
                    }

                    yield f"data: {json.dumps(chunk)}\n\n"
                    await asyncio.sleep(0.04)

                final_chunk = {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                }

                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            finally:
                await release_request()

        return StreamingResponse(
            generate(),
            media_type="text/event-stream"
        )

    try:
        await asyncio.sleep(simulated_delay)

        return {
            "id": response_id,
            "object": "chat.completion",
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": answer
                },
                "finish_reason": "stop"
            }]
        }

    finally:
        await release_request()
