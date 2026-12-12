"""Exercise inference, dashboard detail, counter movement, and idle cleanup."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def read(request, timeout=5):
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def engine():
    status = read("http://127.0.0.1:6769/api/status")
    assert not status["errors"], status["errors"]
    return status["engines"]["0"]


def generate(model):
    payload = {
        "model": model, "prompt": "List the numbers from one to one hundred.",
        "max_tokens": 1024, "ignore_eos": True, "temperature": 0,
    }
    request = Request(
        "http://127.0.0.1:8000/v1/completions", json.dumps(payload).encode(),
        {"Content-Type": "application/json",
         "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]},
    )
    return read(request, timeout=180)["usage"]["completion_tokens"]


if __name__ == "__main__":
    before = engine()
    seen, blocks = False, 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        inference = pool.submit(generate, before["model"])
        while not inference.done():
            state = engine()
            for row in state["snapshot"]["requests"]:
                if row["state"] == "RUNNING" and row["output"] > 0:
                    seen = True
                    blocks = max(blocks, row["unique_blocks"] or 0)
            time.sleep(0.4)
        tokens = inference.result()
    assert seen and blocks > 0, "No active decoding request with physical blocks sampled"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = engine()
        generated = state["values"]["generation_tokens_total"]
        if (generated >= before["values"]["generation_tokens_total"] + tokens
                and not state["snapshot"]["requests"]
                and state["values"]["num_requests_running"] == 0):
            print(f"Verified {tokens} completion tokens, {blocks} peak sampled "
                  "request blocks, counter movement, and return to idle.")
            break
        time.sleep(1)
    else:
        raise AssertionError("Timed out waiting for counters and idle state")
