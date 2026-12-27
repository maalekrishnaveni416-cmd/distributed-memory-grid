"""Performance benchmark for the local inference API."""

import asyncio
import json
import statistics
import time

import httpx
import psutil
import websockets
from transformers import AutoTokenizer


BASE_URL = "http://127.0.0.1:8000"
WS_URL = "ws://127.0.0.1:8000/ws/inference/generate"

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

PROMPT = "Explain distributed computing in simple words."
MAX_TOKENS = 64
RUNS = 3


def find_server():
    try:
        for connection in psutil.net_connections(kind="tcp"):
            if (
                connection.laddr
                and connection.laddr.port == 8000
                and connection.status == psutil.CONN_LISTEN
                and connection.pid
            ):
                return psutil.Process(connection.pid)
    except psutil.Error:
        pass

    return None


def memory_mb(process):
    try:
        if process:
            return process.memory_info().rss / (1024 ** 2)
    except psutil.Error:
        pass

    return None


async def http_test(client, prompt):
    start = time.perf_counter()

    response = await client.post(
        f"{BASE_URL}/inference/generate",
        json={
            "prompt": prompt,
            "max_tokens": MAX_TOKENS,
        },
    )

    response.raise_for_status()

    data = response.json()
    elapsed = time.perf_counter() - start

    if not data["generated_text"].strip():
        raise RuntimeError("Empty HTTP response")

    return data["generated_text"], elapsed


async def websocket_test():
    chunks = []
    first_chunk = None

    async with websockets.connect(WS_URL) as ws:
        start = time.perf_counter()

        await ws.send(json.dumps({
            "prompt": PROMPT,
            "max_tokens": MAX_TOKENS,
        }))

        while True:
            message = json.loads(
                await asyncio.wait_for(
                    ws.recv(),
                    timeout=40
                )
            )

            if message["type"] == "token":
                if first_chunk is None:
                    first_chunk = time.perf_counter() - start

                chunks.append(message["text"])

            elif message["type"] == "done":
                elapsed = time.perf_counter() - start
                break

            elif message["type"] == "error":
                raise RuntimeError(message["message"])

    text = "".join(chunks)

    if not text.strip():
        raise RuntimeError("Empty streaming response")

    return text, first_chunk, elapsed


async def main():
    print("=" * 60)
    print("DISTRIBUTED MEMORY GRID")
    print("LOCAL INFERENCE BENCHMARK")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
    )

    server = find_server()

    http_times = []
    first_times = []
    stream_times = []
    speeds = []

    async with httpx.AsyncClient(timeout=60) as client:

        status = await client.get(
            f"{BASE_URL}/inference/status"
        )

        status.raise_for_status()

        if not status.json()["backend_configured"]:
            raise RuntimeError("Backend unavailable")

        print("\nBackend connected successfully")

        print("\n[1/4] Warm-up request")

        await http_test(client, "Say hello.")

        before = memory_mb(server)

        print("\n[2/4] HTTP inference benchmark")

        for i in range(RUNS):
            text, elapsed = await http_test(client, PROMPT)

            tokens = len(
                tokenizer.encode(
                    text,
                    add_special_tokens=False,
                )
            )

            speed = tokens / elapsed

            http_times.append(elapsed)
            speeds.append(speed)

            print(
                f"Run {i + 1}: "
                f"{elapsed:.3f}s | "
                f"{tokens} output tokens | "
                f"{speed:.2f} tokens/sec"
            )

        print("\n[3/4] WebSocket benchmark")

        for i in range(RUNS):
            text, first, elapsed = await websocket_test()

            first_times.append(first)
            stream_times.append(elapsed)

            print(
                f"Run {i + 1}: "
                f"First chunk {first:.3f}s | "
                f"Total {elapsed:.3f}s"
            )

        print("\n[4/4] Concurrent request benchmark")

        prompts = [
            "Explain artificial intelligence.",
            "Explain cloud computing.",
            "Explain machine learning.",
        ]

        start = time.perf_counter()

        results = await asyncio.gather(
            *[http_test(client, p) for p in prompts],
            return_exceptions=True,
        )

        concurrent_time = time.perf_counter() - start

        successful = 0

        for i, result in enumerate(results, 1):
            if isinstance(result, Exception):
                print(f"Request {i}: Failed - {result}")
            else:
                successful += 1
                print(
                    f"Request {i}: "
                    f"Completed in {result[1]:.3f}s"
                )

        after = memory_mb(server)

        success_rate = successful / len(prompts) * 100

        print("\n" + "=" * 60)
        print("FINAL PERFORMANCE REPORT")
        print("=" * 60)

        print(f"Model: {MODEL_NAME}")
        print("Device: CPU")
        print(f"Token limit: {MAX_TOKENS}")

        print(
            f"Average HTTP latency: "
            f"{statistics.mean(http_times):.3f}s"
        )

        print(
            f"Average first chunk latency: "
            f"{statistics.mean(first_times):.3f}s"
        )

        print(
            f"Average streaming duration: "
            f"{statistics.mean(stream_times):.3f}s"
        )

        print(
            f"Estimated output throughput: "
            f"{statistics.mean(speeds):.2f} tokens/sec"
        )

        print(f"Concurrent requests: {len(prompts)}")
        print(f"Successful requests: {successful}")
        print(f"Concurrent success rate: {success_rate:.2f}%")
        print(f"Concurrent duration: {concurrent_time:.3f}s")

        if before is not None and after is not None:
            print(f"Server RAM before: {before:.2f} MB")
            print(f"Server RAM after: {after:.2f} MB")
            print(f"RAM difference: {after - before:.2f} MB")
        else:
            print("Server memory information unavailable")

        print("=" * 60)
        print("BENCHMARK COMPLETED")


if __name__ == "__main__":
    asyncio.run(main())