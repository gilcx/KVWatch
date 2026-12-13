# KVWatch V2
(There's also a write-up of this on my portfolio: https://gilcx.github.io/projects/kvwatch/)
**See how [vLLM](https://github.com/vllm-project/vllm) spends time and GPU memory, one request at a time.**

In a live test, I sent the same 15,591-token prompt twice. On the second pass,
vLLM computed just **359 tokens**. The prefix cache supplied the other 15,232.
Both requests looked identical in a total input counter.

KVWatch puts those numbers next to each other. Follow a request from the queue
to its first token, watch it generate a response, and see how much of each GPU's
key-value (KV) cache it occupies along the way.

[Quick start](#quick-start) · [Add to an existing deployment](#add-to-an-existing-deployment) · [How it works](#how-it-works) · [Development](#development)

![KVWatch Overview showing five live requests, per-request history, cache occupancy, draft acceptance and memory allocation on four GPUs](docs/overview.png)

*I captured these screenshots while running Qwen4-35B-A3B on four RTX 3060s.
Of the five active requests above, two share 44 physical KV blocks.*

## Where did my VRAM go?

In the example above, each GPU has **11 of 12 GiB in use**, yet the KV cache
is only **45.9% full**. Both readings make sense. vLLM reserved 3.53 GiB per
GPU for the cache, and requests currently occupy 1.62 GiB of that pool.
Another 1.91 GiB is available for KV blocks even though the driver counts it
as allocated memory.

The **GPU memory** bar breaks down each device's allocation. Hover over a segment
or read the legend to find model weights and buffers, draft weights, n-gram
storage, CUDA graphs, the KV pool, other GPU usage and free VRAM. The categories
depend on what the worker can measure. Host- and disk-backed n-gram tables get
a separate note.

Open **Diagnostics** to compare utilization, temperature, power and clock speeds
across GPUs. **Deep Dive** shows how vLLM divides the pool into physical blocks
and groups layers by cache type.

![Diagnostics showing the VRAM breakdown, utilization, temperature, power and clock speed on four RTX 3060s](docs/gpu-memory.png)

*At 81.8% cache occupancy, each GPU held 2.89 GiB of active KV blocks.
All four reported 94% utilization, but their temperatures ranged from 47.3 to 67.1 °C.*

## Watch the prompt go in and the answer come out

![Diagnostics with green output throughput, purple total input, orange computed input and blue time to first token](docs/throughput.png)

*Five minutes of live traffic. I sent 37 requests totaling 1,131,512 input
tokens. The orange chart counted 372,088 locally computed tokens, exactly
matching the sum in Past requests. Combined output peaked at 602 tok/s.*

Choose a 1, 5, 15 or 60-minute window. Hover over a chart or focus it and use
the arrow keys to inspect individual samples.

| Chart | What it measures | What to look for |
| --- | --- | --- |
| **Total input** · purple | Prompt tokens reported per second, including cache hits | How much context are clients sending? |
| **Computed input** · orange | Uncached prompt tokens completed per second across concurrent requests | How much of that context did the engine process locally? |
| **Decode** · green | Output tokens generated per second across the engine | Does generation slow down when another long prompt arrives? |
| **First token** · blue | Average wait for the first output token in each interval | Did users wait longer during that burst? |

A long prompt can take several seconds to process. This stage is called
**prefill**. vLLM can report the full prompt count when output starts, so the
purple spike may arrive after the orange line has already been moving.
Compare totals over the whole request when checking cache reuse.

**The area under the orange steps counts tokens.** Each step covers the time
between two samples. KVWatch divides newly completed tokens by the elapsed
seconds and displays the sum for the measured intervals below the chart.
A brief burst shares its interval with any idle time. Gaps indicate missing
measurements or a fresh counter baseline.

I checked the area under the graph against vLLM's independent
`vllm:prompt_tokens_by_source_total{source="local_compute"}` counter in live tests.

| Workload | Area under the orange steps | vLLM local compute |
| --- | ---: | ---: |
| First pass, 15,591 input tokens | 15,591 | 15,591 |
| Same prompt with prefix caching | 359 | 359 |
| Two overlapping requests, 6,100 and 4,300 tokens | 10,400 | 10,400 |

## Follow one request

![Live requests showing eight running sequences, two waiting requests and 44 shared blocks on two rows](docs/queue.png)

*I sent ten requests to an engine configured for eight active sequences.
The last two waited for a slot while the KV cache was 80.5% full.
All ten finished without a preemption.*

1. In **Overview**, click a live request ID. Check its state, age, prompt and
   output lengths, output limit, preemptions and physical KV blocks per GPU.
   Two requests can share a cached prefix, so adding their individual
   footprints can count the same block twice.
2. Once it finishes, find the same ID in **Past requests**. Compare total
   input with locally computed input, then check the finish reason, elapsed
   time, peak observed KV footprint in GiB and percentage of the pool.
3. If the first token took a while, compare the request's timings below with
   queue time, waiting requests and preemptions in **Diagnostics**. The
   first-token and end-to-end P95 charts estimate the slower end of the
   distribution from vLLM's histogram buckets.

| Per-request reading | How to interpret it |
| --- | --- |
| **TTFT** | Time from arrival to first output, including the queue. |
| **Computed tok/s** | Locally computed prompt tokens divided by time from first scheduling to first output. This includes time sharing the engine with other requests. |
| **Output tok/s** | Tokens after the first output batch divided by the remaining decode time. A single batch gives no measurable interval. |

A dash means the measurement is unavailable. For example, KVWatch leaves the
computed rate blank when a session receives multiple input updates or vLLM
doesn't provide per-request prefill statistics.

### Is the drafter pulling its weight?

With speculative decoding enabled, check **Draft acceptance by position**.
In the Overview screenshot, the model accepted the first token on 91.7%
of drafts and the third on just 1.6%. Compare those
bars with decode throughput and the drafter's share of VRAM when trying
different draft lengths.

The Overview bars cover five minutes. Diagnostics uses your selected window.
For prefix hits and draft acceptance, **Current** covers the latest interval
and **Last recorded** gives the cumulative ratio since engine startup.

## Quick start

The [Compose example](examples/compose.kvwatch.yaml) starts vLLM and KVWatch
on a Linux host with NVIDIA GPUs, Docker Compose and GPU access in containers.
It uses host networking, a local model directory and four-way tensor parallelism.
Adjust `--tensor-parallel-size` and the serving flags for your hardware and model.

```sh
git clone https://github.com/gilcx/KVWatch.git
cd KVWatch
export MODEL_DIR=/absolute/path/to/your/model
export VLLM_API_KEY="$(openssl rand -hex 32)"
docker compose --project-directory . -f examples/compose.kvwatch.yaml up -d --build
```

Open [KVWatch on port 6769](http://localhost:6769). Once vLLM is ready, send
a long prompt through your usual client on port 8000 with the key above.
Repeat it with the same prefix and compare the two rows in **Past requests**.

The example binds the dashboard to all host interfaces. Set
`DASHBOARD_ADDR` to `127.0.0.1:6769` in the Compose file for local-only access.
The dashboard exposes request metadata without authentication.

## Add to an existing deployment

Mount this repository's `scheduler/` directory at `/opt/kvwatch` in the vLLM
container. Add the following to the engine's startup script, keeping your
model and serving arguments.

```sh
export PYTHONPATH="/opt/kvwatch${PYTHONPATH:+:$PYTHONPATH}"
export KVWATCH_RUN_DIR="$(mktemp -d /tmp/kvwatch.XXXXXXXX)"
vllm serve /model \
  --worker-cls kvwatch_v2.worker.KVWatchWorker \
  --scheduler-cls kvwatch_v2.scheduler.KVWatchScheduler
```

The two class flags activate the hooks. The example Compose entrypoint uses
`KVWATCH_ENABLED=1` to add them and `0` to omit them. When invoking vLLM
directly, remove both flags to return to its default classes.

From the repository root, run the dashboard on the same Linux host. This
assumes the engine's metrics and snapshot ports are reachable over loopback.

```sh
docker build -t kvwatch .
docker run --rm --network host --gpus all \
  -e DASHBOARD_ADDR=127.0.0.1:6769 kvwatch
```

<details>
<summary>Configuration and endpoint reference</summary>

### Engine container

| Variable | Default | Purpose |
| --- | --- | --- |
| `KVWATCH_ENABLED` | `1` in the example | Switch used by the Compose entrypoint |
| `KVWATCH_INTERVAL_SECONDS` | `1.0` | Minimum time between live request snapshots, floor of 0.1 seconds |
| `KVWATCH_HOST` | `127.0.0.1` | Snapshot listener address |
| `KVWATCH_PORT` | `6768` | Base port plus the data-parallel rank |
| `KVWATCH_RUN_DIR` | Unset | Fresh writable directory shared by scheduler and workers for per-GPU startup inventories |

### Dashboard container

| Variable | Default | Purpose |
| --- | --- | --- |
| `DASHBOARD_ADDR` | `:6769` | Dashboard and API listen address |
| `VLLM_METRICS_URL` | `http://127.0.0.1:8000/metrics` | vLLM Prometheus metrics |
| `VLLM_VERSION_URL` | `http://127.0.0.1:8000/version` | vLLM version |
| `KVWATCH_URL` | `http://127.0.0.1:6768/kv-cache` | Scheduler snapshot for rank zero |
| `WEB_ROOT` | `web` | Static dashboard files |

</details>

## How it works

KVWatch reads vLLM's Prometheus endpoint directly. You can run it without
a separate Prometheus server or changes to your inference client. The
dashboard collects request IDs, timings and counts. Prompt and response
text stay out of the telemetry.

| Component | Responsibility |
| --- | --- |
| [Python scheduler](scheduler/kvwatch_v2/scheduler.py) | Samples live requests and their [physical blocks](scheduler/kvwatch_v2/snapshot.py). Counts completed prefill chunks after subtracting cached and in-flight tokens, then reconciles each request with vLLM's count at first output. |
| [GPU worker](scheduler/kvwatch_v2/worker.py) | Inventories [model storage](scheduler/kvwatch_v2/storage.py) and records CUDA graph memory when available. Writes a temporary JSON inventory per GPU at startup. |
| [Go collector](server/collector.go) | Reads [official metrics](server/metrics.go), snapshots and [NVIDIA driver readings](server/sources.go) every two seconds. Computes rates and [latency percentiles](server/histogram.go) per engine. |
| [React and TypeScript dashboard](web/src/App.tsx) | Polls `/api/status` and `/api/history?engine=0`. Opening another tab reuses the same engine samples. |

The dashboard keeps an hour of history in memory. Restarting it clears the
graphs. Each engine holds its own [100 most recent finished request IDs](scheduler/kvwatch_v2/completed.py)
until it restarts. A short request can finish between live snapshots and
still appear in Past requests. Live rows expire after six seconds without
a fresh snapshot.

### Compatibility

The Compose example pins vLLM 0.34.0. I tested tensor parallelism, prefix
caching and MTP speculative decoding on four RTX 3060 GPUs. I also checked
the token counts above on a custom Qwen4 build. The hooks
use vLLM internals that vary by release. Verify the counters on your build,
especially with multiple engines.

## Development

| Directory | Commands |
| --- | --- |
| [web](web/) | `npm ci`, `npm test`, `npm run build`. For development, `npm run dev` proxies API calls to port 6769. |
| [server](server/) | With Go 1.25+, run `go test ./...`. After building the web bundle, run `WEB_ROOT=../web/dist go run .`. |
| [scheduler](scheduler/) | `python3 -m unittest` runs the accounting tests without a GPU or vLLM installation. |

The [Docker build](Dockerfile) runs the frontend and Go tests. Run the
Python tests separately. For an end-to-end check on an idle deployment,
export `VLLM_API_KEY` and run `python3 checks/live.py` from the repository
root. The [check](checks/live.py) requests a 1,024-token completion and
verifies live blocks, token counts and the return to idle.

## License

[MIT](LICENSE)
