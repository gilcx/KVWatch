# KVWatch V2

A live observability dashboard for [vLLM](https://github.com/vllm-project/vllm).
The inference process publishes small request snapshots, a Go service collects
vLLM's official Prometheus metrics plus those snapshots, and a React
application renders both. KVWatch observes traffic from the side: it never
intercepts client responses, keeps only request metadata (never prompt or
response content), and writes nothing to disk.

## What you get

- **Live requests** — state, prompt/output/context sizes, unique KV blocks per
  GPU, shared (prefix-cache) blocks, preemptions, and per-request detail.
- **Past requests** — the latest 100 finished requests per engine: finish
  reason, duration, peak KV footprint, TTFT, and per-request decode tok/s.
- **Throughput** — engine-wide input tok/s, *computed input tok/s* (prefix-cache
  hits excluded — the rate the tensor cores actually worked at), output tok/s,
  and requests/s.
- **Cache and speculative decoding** — prefix hit rate and draft acceptance
  shown two ways (last scrape interval and cumulative since engine start), plus
  draft acceptance by position.
- **KV cache** — occupancy, occupied/reserved per GPU, token capacity, and a
  5-minute occupancy chart.
- **GPU memory** — per-GPU stacked bars: model weights, draft model, n-gram
  tables, CUDA graphs, KV occupied/available, other, and free.
- **History** — one rolling hour of every rate and latency percentile
  (interval means and histogram-interpolated P95s).

## How it works

1. **Engine hooks** (`KVWatchScheduler`, `KVWatchWorker`) sample the vLLM
   request table at most once per second on the engine thread and publish a
   metadata-only snapshot on loopback, port `6768 + rank`.
2. **Go collector** scrapes vLLM's `/metrics` and the snapshots every two
   seconds, derives rates from counter deltas, and keeps an hour of history in
   memory.
3. **React dashboard** polls the Go service. Opening more browser tabs does not
   increase the engine sampling rate.

State lives entirely in memory: history resets when the dashboard restarts;
the finished-request list lives in engine memory, survives dashboard restarts,
and clears when the engine restarts.

## Quick start (Docker Compose)

`examples/compose.kvwatch.yaml` is a minimal two-service stack. Adjust the
model path and vLLM flags to your setup, then:

```sh
docker compose -f examples/compose.kvwatch.yaml up -d --build
```

Open <http://localhost:6769>.

## Insert into an existing deployment

The engine side is a pair of vLLM plugin classes. Mount (or copy) this
repository's `scheduler/` directory into the engine container and add:

- environment: `PYTHONPATH` pointing at it, and `KVWATCH_ENABLED=1`
- append to `vllm serve`:
  `--worker-cls kvwatch_v2.worker.KVWatchWorker --scheduler-cls kvwatch_v2.scheduler.KVWatchScheduler`

With `KVWATCH_ENABLED=0` — or by simply not passing the flags — the engine runs
as stock vLLM. The dashboard is the bundled `Dockerfile` (Go collector plus the
static web bundle); run it anywhere that can reach both the metrics endpoint
and the snapshot port.

## Configuration

Scheduler (engine container):

| Variable | Default | Meaning |
|---|---|---|
| `KVWATCH_ENABLED` | `0` | `1` enables telemetry hooks |
| `KVWATCH_INTERVAL_SECONDS` | `1.0` | Sampling interval, minimum `0.1` |
| `KVWATCH_HOST` | `127.0.0.1` | Snapshot listener bind address |
| `KVWATCH_PORT` | `6768` | Base port; each DP rank adds its index |
| `KVWATCH_RUN_DIR` | unset | Temp dir for per-GPU worker memory inventories; required for the per-GPU breakdown bars |

Dashboard (Go service):

| Variable | Default | Meaning |
|---|---|---|
| `DASHBOARD_ADDR` | `:6769` | Listen address |
| `VLLM_METRICS_URL` | `http://127.0.0.1:8000/metrics` | Prometheus endpoint |
| `VLLM_VERSION_URL` | `http://127.0.0.1:8000/version` | Version endpoint |
| `KVWATCH_URL` | `http://127.0.0.1:6768/kv-cache` | Scheduler snapshot endpoint |
| `WEB_ROOT` | bundled `web/` | Static assets (dev override) |

## Reading the numbers

- **Cadence.** Engine snapshots at most 1/s; collector scrapes every 2 s;
  history window is one hour. Short requests can finish between samples; stale
  live rows drop after six seconds. Counter resets start a new rate baseline;
  missing observations render as a dash.
- **Prefill tok/s** counts prompt tokens *accepted* per second, including
  tokens served from the prefix cache.
- **Computed input tok/s** applies the same delta to a cumulative counter the
  scheduler maintains engine-side from `num_computed_tokens` (prefix-cache
  hits excluded), sampled every second — so the chart updates *during*
  prefill. vLLM's own Prometheus by-source
  (`vllm:prompt_tokens_by_source_total{source="local_compute"}`) counter is the
  fallback; it only flushes when output starts, which is why the same metric
  derived from it alone spikes at first token instead of tracking progress.
  The gap between prefill and computed input tok/s is your prefix-cache
  benefit, in tok/s.
- **TTFT** (past requests) runs from request arrival to the first output
  token, including queue time.
- **Output tok/s** (past requests) counts tokens after the first output batch
  over the remaining decode interval; a single output batch has no measurable
  interval. Both per-request rates are effective rates for that request, not
  raw hardware speed.
- **Computed tok/s** (past requests) divides the prompt tokens the GPU actually
  computed (`num_computed_tokens`, prefix-cache hits excluded) by the
  scheduling-to-first-output interval — the per-request true prefill rate,
  free of both cache inflation and scrape-interval smearing.
- **Current vs. last recorded.** Interval ratios render a dash when the last
  scrape window had no new prefix queries or drafts (idle engine); the last
  recorded column is the cumulative ratio since engine start.
- **Latency charts** show interval means and P95 values interpolated from the
  official histogram buckets.

## Source map

| Question | Source | Implementation |
|---|---|---|
| How busy is each engine? How full is its cache? | vLLM Prometheus gauges | `server/metrics.go` |
| How large is the cache? What dtype and block size? | Labels on vLLM's cache configuration metric | `server/metrics.go` |
| How fast are tokens generated? How often do prefixes and draft tokens hit? | Changes in official counters | `server/metrics.go` |
| How fast did the tensor cores actually work on input, cache hits excluded? | Scheduler cumulative `computed_total` (live), Prometheus `local_compute` counter (fallback) | `server/metrics.go`, `scheduler/kvwatch_v2/scheduler.py` |
| What do latency distributions look like? | Changes in official histogram sums, counts, buckets | `server/histogram.go` |
| Which requests hold blocks, share them, or wait? | Engine request table and `KVCacheManager.get_blocks()` | `scheduler/kvwatch_v2/snapshot.py` |
| How are cache groups and reserved physical bytes laid out? | Engine allocator configuration | `scheduler/kvwatch_v2/snapshot.py` |
| What is each GPU actually using? | NVIDIA driver via `nvidia-smi` | `server/sources.go` |
| What changed during the last hour? | Collector's per-engine in-memory history | `server/collector.go`, `web/src/History.tsx` |

## Development

- `web/`: `npm ci`, `npm run dev` (Vite with an API proxy to a running
  dashboard), `npm test`, `npm run build` (strict TypeScript check plus
  production bundle).
- `server/`: `go test ./...` with Go 1.25+. Local run:
  `WEB_ROOT=../web/dist DASHBOARD_ADDR=:6770 go run .`
- `scheduler/`: `python3 -m unittest`; the accounting tests run without a GPU
  or vLLM installation.
- The multi-stage Docker build runs all three test suites and packages the Go
  executable plus static assets into the runtime image.

With a model running, `checks/live.py` sends a bounded 1,024-token completion
and checks the live request, physical blocks, official token counter, and the
return to idle. It reads `VLLM_API_KEY` from the environment; run it when the
model is idle.

## Compatibility

Verified against vLLM 0.34.0 on four RTX 3060 GPUs with tensor parallelism,
prefix caching, and MTP speculative decoding: the dashboard sampled live
request blocks, official token counters, throughput, latency, and speculative
acceptance, and returned to idle cleanly. vLLM 0.35+ and multi-engine
deployments require their own verification.

## License

MIT — see [LICENSE](LICENSE).