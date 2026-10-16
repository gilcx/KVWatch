from __future__ import annotations

import html
import json
import os
import re
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

try:
    import pynvml
except ImportError:
    pynvml = None

import math
KVWATCH_URL = os.getenv(
    "KVWATCH_URL",
    "http://vllm:6768/kv-cache",
)

# Optional explicit list for unusual/multi-node layouts. For the normal local
# internal-DP case this is not required: the dashboard auto-discovers one
# KVWatch endpoint per DP rank by incrementing KVWATCH_URL's base port.
KVWATCH_URLS_ENV = os.getenv("KVWATCH_URLS", "").strip()

VLLM_METRICS_URL = os.getenv(
    "VLLM_METRICS_URL",
    "http://vllm:8000/metrics",
)

DOCKER_SOCKET = os.getenv(
    "DOCKER_SOCKET",
    "/var/run/docker.sock",
)

VLLM_CONTAINER_NAME = os.getenv(
    "VLLM_CONTAINER_NAME",
    "vllm_service_kvwatch",
)

HOST = os.getenv("DASHBOARD_HOST", "0.0.0.0")
PORT = int(os.getenv("DASHBOARD_PORT", "6769"))

# How often the in-process history ring buffer accepts a new sample. Browser
# polls may arrive more often; sampling is time-based so multiple viewers do
# not multiply history.
HISTORY_INTERVAL_SECONDS = float(os.getenv("DASHBOARD_HISTORY_INTERVAL", "2"))
# Number of retained history points (2s cadence => 1 hour at the default).
HISTORY_MAX_POINTS = int(os.getenv("DASHBOARD_HISTORY_POINTS", "1800"))

# Startup log parsing cache TTL. Docker log fetches are the most expensive
# upstream call, so results are cached briefly instead of refetched on every
# browser poll.
STARTUP_LOG_TTL_SECONDS = float(os.getenv("DASHBOARD_STARTUP_TTL", "60"))


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def bytes_to_gib(value: int | float | None) -> str:
    if value is None:
        return "Unknown"

    return f"{float(value) / 1024**3:.3f} GiB"


def _gib_from_bytes(value: int | float | None) -> float | None:
    if value is None:
        return None

    return round(float(value) / 1024**3, 6)


def _num(value: Any) -> float | None:
    """Coerce to float, rejecting bool/None/strings."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int_or_none(value: Any) -> int | None:
    n = _num(value)
    return None if n is None else int(round(n))


def fetch_json(url: str, timeout: float = 2.0) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json"},
    )

    with urllib.request.urlopen(
        request,
        timeout=timeout,
    ) as response:
        return json.load(response)


def fetch_text(url: str, timeout: float = 2.0) -> str:
    request = urllib.request.Request(
        url,
        headers={"Accept": "text/plain"},
    )

    with urllib.request.urlopen(
        request,
        timeout=timeout,
    ) as response:
        return response.read().decode(
            "utf-8",
            errors="replace",
        )


def kvwatch_urls_for_startup(startup: dict[str, Any]) -> list[str]:
    """
    Return the KVWatch endpoints that should exist for this local deployment.

    KVWATCH_PORT is treated by KVWatchScheduler as a base port and each local
    DP rank listens on base+rank. An explicit KVWATCH_URLS environment variable
    overrides auto-discovery for custom layouts.
    """

    if KVWATCH_URLS_ENV:
        explicit = [
            item.strip()
            for item in re.split(r"[,\s]+", KVWATCH_URLS_ENV)
            if item.strip()
        ]
        if explicit:
            return explicit

    dp_size = int(
        startup.get("data_parallel_size_local")
        or startup.get("data_parallel_size")
        or 1
    )
    dp_size = max(dp_size, 1)

    if dp_size == 1:
        return [KVWATCH_URL]

    parsed = urllib.parse.urlsplit(KVWATCH_URL)
    try:
        base_port = parsed.port
    except ValueError:
        base_port = None

    # The normal/default KVWatch URL always has an explicit port. If somebody
    # supplies a URL without one, use the scheme default as a reasonable base.
    if base_port is None:
        base_port = 443 if parsed.scheme == "https" else 80

    hostname = parsed.hostname or "vllm"
    host_for_netloc = f"[{hostname}]" if ":" in hostname else hostname

    urls: list[str] = []
    for local_rank in range(dp_size):
        netloc = f"{host_for_netloc}:{base_port + local_rank}"
        urls.append(
            urllib.parse.urlunsplit(
                (
                    parsed.scheme or "http",
                    netloc,
                    parsed.path or "/kv-cache",
                    parsed.query,
                    parsed.fragment,
                )
            )
        )

    return urls


def _snapshot_dp_rank(snapshot: dict[str, Any], fallback: int) -> int:
    for key in ("dp_rank", "data_parallel_rank", "engine", "engine_index"):
        value = snapshot.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return fallback


def _snapshot_age_seconds(snapshot: dict[str, Any]) -> float | None:
    updated_at = snapshot.get("updated_at_unix")
    if not isinstance(updated_at, (int, float)):
        return None
    return max(0.0, time.time() - float(updated_at))


# ---------------------------------------------------------------------------
# vLLM Prometheus metrics parsing
# ---------------------------------------------------------------------------

def _parse_prometheus_labels(metric_and_labels: str) -> dict[str, str]:
    """Parse simple Prometheus string labels from one metric sample."""

    if "{" not in metric_and_labels or "}" not in metric_and_labels:
        return {}

    label_text = metric_and_labels.split("{", 1)[1].rsplit("}", 1)[0]
    labels: dict[str, str] = {}

    # vLLM's labels used here (model_name, engine, reason, sleep_state,
    # finished_reason, source, position, le) are ordinary quoted strings.
    # This intentionally avoids pulling in a Prometheus parser.
    for match in re.finditer(
        r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"',
        label_text,
    ):
        key = match.group(1)
        value = match.group(2)
        value = value.replace(r'\"', '"').replace(r'\\', '\\')
        labels[key] = value

    return labels


# Histograms (vLLM v0.28.0, V1 PrometheusStatLogger). Buckets are cumulative
# per label series; the exposition format ends each histogram with the
# _count / _sum samples. We pool (sum) across engines, which gives a
# deployment-wide distribution rather than a per-engine one.
HISTOGRAM_NAMES = (
    "time_to_first_token_seconds",
    "inter_token_latency_seconds",
    "request_time_per_output_token_seconds",
    "e2e_request_latency_seconds",
    "request_queue_time_seconds",
    "request_inference_time_seconds",
    "request_prefill_time_seconds",
    "request_decode_time_seconds",
    "request_prompt_tokens",
    "request_generation_tokens",
)

# Cumulative counters we track for window rates.
COUNTER_NAMES = (
    "num_preemptions",
    "prompt_tokens",
    "generation_tokens",
    "prefix_cache_queries",
    "prefix_cache_hits",
    "spec_decode_num_drafts",
    "spec_decode_num_draft_tokens",
    "spec_decode_num_accepted_tokens",
)


def _new_histogram_bucket_series() -> dict[str, Any]:
    return {
        "sum": 0.0,
        "count": 0.0,
        # le -> cumulative count, in first-seen order (Prometheus emits
        # buckets in ascending le with "+Inf" last).
        "buckets": {},
        "order": [],
    }


def parse_vllm_metrics(metrics_text: str) -> dict[str, Any]:
    """
    Parse the live vLLM gauges, counters, and histograms used by the dashboard.

    vLLM V1 exposes scheduler/KV gauges with an ``engine`` label when multiple
    local engines are present. In an internal data-parallel deployment, each
    DP rank is a separate core engine, so preserving that label lets the
    dashboard show replica-local running/waiting/KV state while still keeping
    aggregate totals for the top-level cards.

    Counters and histograms are cumulative since the vLLM process started;
    the dashboard derives window rates/quantiles from deltas between its own
    history samples.
    """

    values: dict[str, Any] = {
        "num_requests_running": 0.0,
        "num_requests_waiting": 0.0,
        "waiting_capacity": 0.0,
        "waiting_deferred": 0.0,
        # A percentage cannot be summed across independent KV pools. Keep the
        # most-loaded engine as the useful global safety signal.
        "kv_cache_usage_perc": 0.0,
        "engines": {},
        "model_name": None,
        "sleep_state": {},
        "spec_position_series": {},
        "counters": {},
        "request_success": {},
        "histograms": {},
    }

    for name in COUNTER_NAMES:
        values["counters"][name] = 0.0

    for name in HISTOGRAM_NAMES:
        values["histograms"][name] = _new_histogram_bucket_series()

    def engine_values(engine_id: str | None) -> dict[str, float] | None:
        if engine_id is None:
            return None

        engines = values["engines"]
        return engines.setdefault(
            str(engine_id),
            {
                "num_requests_running": 0.0,
                "num_requests_waiting": 0.0,
                "waiting_capacity": 0.0,
                "waiting_deferred": 0.0,
                "kv_cache_usage_perc": 0.0,
            },
        )

    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        try:
            metric_and_labels, raw_value = line.rsplit(None, 1)
            value = float(raw_value)
        except (ValueError, TypeError):
            continue

        labels = _parse_prometheus_labels(metric_and_labels)
        per_engine = engine_values(labels.get("engine"))
        base = metric_and_labels.split("{", 1)[0]
        if base in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_accepted_tokens_per_pos_total"):
            if math.isfinite(value) and value >= 0:
                key = json.dumps([labels.get("engine", ""), labels.get("model_name", "")])
                series = values["spec_position_series"].setdefault(key, {"positions": {}})
                if base == "vllm:spec_decode_num_drafts_total":
                    series["drafts"] = value
                else:
                    position = labels.get("position", "")
                    if position.isdigit():
                        series["positions"][str(int(position))] = value
            if base == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
                continue
        # Prometheus exports counters with a "_total" suffix, so gotta account for that
        # Normalize recognized counters to KVWatch's internal names.
        known_counters = {
            f"vllm:{name}" for name in COUNTER_NAMES
        } | {"vllm:request_success"}

        if base.endswith("_total") and base[:-6] in known_counters:
            base = base[:-6]

        if values["model_name"] is None and labels.get("model_name"):
            values["model_name"] = labels["model_name"]

        if base == "vllm:num_requests_running":
            values["num_requests_running"] += value
            if per_engine is not None:
                per_engine["num_requests_running"] += value

        elif base == "vllm:num_requests_waiting":
            values["num_requests_waiting"] += value
            if per_engine is not None:
                per_engine["num_requests_waiting"] += value

        elif base == "vllm:num_requests_waiting_by_reason":
            reason = labels.get("reason")
            if reason == "capacity":
                values["waiting_capacity"] += value
                if per_engine is not None:
                    per_engine["waiting_capacity"] += value
            elif reason == "deferred":
                values["waiting_deferred"] += value
                if per_engine is not None:
                    per_engine["waiting_deferred"] += value

        elif base == "vllm:kv_cache_usage_perc":
            values["kv_cache_usage_perc"] = max(
                values["kv_cache_usage_perc"],
                value,
            )
            if per_engine is not None:
                per_engine["kv_cache_usage_perc"] = max(
                    per_engine["kv_cache_usage_perc"],
                    value,
                )

        elif base == "vllm:engine_sleep_state":
            state = labels.get("sleep_state")
            if state and value > 0.5:
                engine_id = labels.get("engine", "0")
                values["sleep_state"][engine_id] = state
            continue

        elif base in {f"vllm:{name}" for name in COUNTER_NAMES}:
            counter_name = base.split(":", 1)[1]
            values["counters"][counter_name] += value
            continue

        elif base == "vllm:request_success":
            reason = labels.get("finished_reason", "unknown")
            values["request_success"][reason] = (
                values["request_success"].get(reason, 0.0) + value
            )
            continue

        else:
            matched = None
            for name in HISTOGRAM_NAMES:
                if base == f"vllm:{name}_bucket":
                    matched = (name, "bucket", labels.get("le"))
                    break
                if base == f"vllm:{name}_sum":
                    matched = (name, "sum", None)
                    break
                if base == f"vllm:{name}_count":
                    matched = (name, "count", None)
                    break

            if matched is None:
                continue

            name, kind, le = matched
            series = values["histograms"][name]
            if kind == "bucket":
                if le is None:
                    continue
                if le not in series["buckets"]:
                    series["buckets"][le] = 0.0
                    series["order"].append(le)
                series["buckets"][le] += value
            elif kind == "sum":
                series["sum"] += value
            else:
                series["count"] += value

    values["engine_count"] = len(values["engines"])
    return values


def serialize_histograms(
    histograms: dict[str, Any],
) -> dict[str, Any]:
    """Convert internal histogram state to a JSON-friendly structure."""

    out: dict[str, Any] = {}
    for name, series in histograms.items():
        out[name] = {
            "sum": series.get("sum", 0.0),
            "count": series.get("count", 0.0),
            "buckets": [
                [le, series["buckets"][le]] for le in series.get("order", [])
            ],
        }
    return out


def histogram_delta(
    latest: dict[str, Any] | None,
    oldest: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """
    Subtract an older cumulative histogram snapshot from the newest one.

    ``latest``/``oldest`` use the serialize_histograms() shape. Returns a
    per-window histogram with non-cumulative bucket deltas, or None when no
    valid window exists (e.g. the vLLM process restarted between samples).
    """

    if not isinstance(latest, dict):
        return None

    out: dict[str, Any] = {"sum": 0.0, "count": 0.0, "buckets": []}

    for le, count in latest.get("buckets", []):
        out["buckets"].append([le, float(count)])

    # Normalize le values: Prometheus exposes them as strings; the +Inf
    # bucket is represented as None downstream.
    def _norm_le(le: Any) -> float | None:
        if le is None:
            return None
        try:
            value = float(le)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    for i, (le, count) in enumerate(out["buckets"]):
        out["buckets"][i] = [_norm_le(le), float(count)]

    if isinstance(oldest, dict) and oldest.get("buckets"):
        old = {
            _norm_le(le): float(count) for le, count in oldest.get("buckets", [])
        }
        for i, (le, count) in enumerate(out["buckets"]):
            prev = old.get(le)
            out["buckets"][i] = [
                le,
                max(0.0, count - prev) if prev is not None else count,
            ]
        out["sum"] = max(0.0, float(latest.get("sum", 0.0)) - float(oldest.get("sum", 0.0)))
        out["count"] = max(0.0, float(latest.get("count", 0.0)) - float(oldest.get("count", 0.0)))

    if out["count"] <= 0:
        return None

    return out


def histogram_quantile(
    buckets: list[list[Any]],
    total: float,
    q: float,
) -> float | None:
    """
    Quantile of a non-cumulative-per-window histogram.

    ``buckets`` rows are [le, count] in ascending le order; le may be None for
    the +Inf bucket (its count is included in ``total``). Interpolates linearly
    within the bucket that contains the target rank.
    """

    if not buckets or total <= 0:
        return None

    target = total * q
    prev_le = 0.0
    prev_count = 0.0

    for raw_le, count in buckets:
        count = max(0.0, float(count))
        le = raw_le
        if le is not None:
            try:
                le = float(le)
            except (TypeError, ValueError):
                le = prev_le
        if prev_count + count < target - 1e-9:
            prev_le = le
            prev_count += count
            continue

        if le is None:
            # Target is beyond the last finite bucket; the upper bound of the
            # last bucket is the only honest answer.
            return prev_le

        span = le - prev_le
        if count <= 0 or span <= 0:
            return le
        fraction = (target - prev_count) / count
        return prev_le + fraction * span

    return prev_le


# ---------------------------------------------------------------------------
# Stale KVWatch reconciliation (unchanged semantics)
# ---------------------------------------------------------------------------

def reconcile_stale_kvwatch(
    kvwatch: dict[str, Any],
    metrics: dict[str, float],
    snapshot_age_seconds: float | None,
    stale_after_seconds: float = 3.0,
) -> dict[str, Any]:
    """
    Keep KVWatch's static cache-layout data, but replace stale runtime state
    with live vLLM metrics.

    Fresh snapshots retain full per-request detail.
    Stale snapshots clear request details because /metrics has no request IDs.
    """

    if (
        snapshot_age_seconds is None
        or snapshot_age_seconds <= stale_after_seconds
    ):
        kvwatch["runtime_source"] = "kvwatch"
        return kvwatch

    cache = kvwatch.setdefault("cache", {})
    running = int(round(metrics.get("num_requests_running", 0.0)))
    waiting = int(round(metrics.get("num_requests_waiting", 0.0)))
    waiting_capacity = int(
        round(metrics.get("waiting_capacity", 0.0))
    )
    waiting_deferred = int(
        round(metrics.get("waiting_deferred", 0.0))
    )
    usage = max(
        0.0,
        min(metrics.get("kv_cache_usage_perc", 0.0), 1.0),
    )

    total_blocks = cache.get("total_physical_blocks")
    total_per_gpu_bytes = cache.get("total_cache_per_gpu_bytes")
    total_tp_bytes = cache.get("total_cache_tp_bytes")

    used_blocks = None
    free_blocks = None

    if isinstance(total_blocks, (int, float)):
        used_blocks = int(round(float(total_blocks) * usage))
        used_blocks = max(
            0,
            min(used_blocks, int(total_blocks)),
        )
        free_blocks = int(total_blocks) - used_blocks

    used_per_gpu_bytes = None
    free_per_gpu_bytes = None

    if isinstance(total_per_gpu_bytes, (int, float)):
        used_per_gpu_bytes = int(
            round(float(total_per_gpu_bytes) * usage)
        )
        free_per_gpu_bytes = (
            int(total_per_gpu_bytes) - used_per_gpu_bytes
        )

    used_tp_bytes = None
    free_tp_bytes = None

    if isinstance(total_tp_bytes, (int, float)):
        used_tp_bytes = int(round(float(total_tp_bytes) * usage))
        free_tp_bytes = int(total_tp_bytes) - used_tp_bytes

    # Per-request detail is no longer trustworthy once the scheduler snapshot
    # is stale, even if live global metrics show active work.
    kvwatch["requests"] = {}
    kvwatch["active_request_count"] = running
    kvwatch["waiting_request_count"] = waiting
    kvwatch["waiting_by_reason"] = {
        "capacity": waiting_capacity,
        "deferred": waiting_deferred,
    }

    cache["physical_usage_percent"] = round(usage * 100.0, 6)
    cache["used_physical_blocks"] = used_blocks
    cache["free_physical_blocks"] = free_blocks

    cache["used_cache_per_gpu_bytes"] = used_per_gpu_bytes
    cache["used_cache_per_gpu_gib"] = _gib_from_bytes(
        used_per_gpu_bytes
    )
    cache["free_cache_per_gpu_bytes"] = free_per_gpu_bytes
    cache["free_cache_per_gpu_gib"] = _gib_from_bytes(
        free_per_gpu_bytes
    )

    cache["used_cache_tp_bytes"] = used_tp_bytes
    cache["used_cache_tp_gib"] = _gib_from_bytes(used_tp_bytes)
    cache["free_cache_tp_bytes"] = free_tp_bytes
    cache["free_cache_tp_gib"] = _gib_from_bytes(free_tp_bytes)

    completely_idle = (
        running == 0
        and waiting == 0
        and waiting_capacity == 0
        and waiting_deferred == 0
        and usage == 0.0
    )

    kvwatch["status"] = (
        "idle"
        if completely_idle
        else "metrics-only"
    )
    kvwatch["runtime_source"] = "vllm-metrics"
    kvwatch["kvwatch_snapshot_stale"] = True

    return kvwatch


# ---------------------------------------------------------------------------
# Docker logs / startup config
# ---------------------------------------------------------------------------

def docker_api_get(
    path: str,
    timeout: float = 3.0,
) -> bytes:
    """
    Minimal HTTP-over-Unix-socket client for Docker Engine.
    """

    import socket

    sock = socket.socket(
        socket.AF_UNIX,
        socket.SOCK_STREAM,
    )
    sock.settimeout(timeout)
    sock.connect(DOCKER_SOCKET)

    request = (
        f"GET {path} HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("utf-8")

    sock.sendall(request)

    chunks: list[bytes] = []

    while True:
        chunk = sock.recv(65536)

        if not chunk:
            break

        chunks.append(chunk)

    sock.close()

    raw = b"".join(chunks)
    header_end = raw.find(b"\r\n\r\n")

    if header_end == -1:
        raise RuntimeError("Invalid response from Docker Engine")

    header = raw[:header_end].decode(
        "latin-1",
        errors="replace",
    )
    body = raw[header_end + 4:]

    status_line = header.splitlines()[0]

    if " 200 " not in status_line:
        raise RuntimeError(
            f"Docker API request failed: {status_line}"
        )

    return body


def get_container_logs(
    container_name: str,
    tail: int | None = 2000,
) -> str:
    encoded_name = urllib.parse.quote(
        container_name,
        safe="",
    )

    path = (
        f"/containers/{encoded_name}/logs"
        f"?stdout=1&stderr=1"
    )

    if tail is not None:
        if tail < 0:
            path += "&tail=all"
        else:
            path += f"&tail={tail}"

    raw = docker_api_get(path)

    # Docker's multiplexed log stream has an 8-byte header per frame:
    # byte 0 = stream type, bytes 4:8 are the payload length.
    output = bytearray()
    position = 0

    while position + 8 <= len(raw):
        payload_length = int.from_bytes(
            raw[position + 4:position + 8],
            byteorder="big",
        )

        payload_start = position + 8
        payload_end = payload_start + payload_length

        if payload_end > len(raw):
            # Non-multiplexed/plain log driver response.
            return raw.decode(
                "utf-8",
                errors="replace",
            )

        output.extend(raw[payload_start:payload_end])
        position = payload_end

    if output:
        return output.decode(
            "utf-8",
            errors="replace",
        )

    return raw.decode(
        "utf-8",
        errors="replace",
    )


def first_match(
    pattern: str,
    text: str,
    flags: int = 0,
) -> str | None:
    match = re.search(pattern, text, flags)

    if not match:
        return None

    return match.group(1)


def parse_vllm_logs(logs: str) -> dict[str, Any]:
    version = first_match(
        r"\bversion\s+([0-9][^\s]*)",
        logs,
    )

    model_path = first_match(
        r"\bmodel\s+(/models/[^\s]+)",
        logs,
    )

    resolved_architecture = first_match(
        r"Resolved architecture:\s*([^\s]+)",
        logs,
    )

    max_model_len = first_match(
        r"Using max model len\s+(\d+)",
        logs,
    )

    def parse_int_config(name: str) -> str | None:
        # vLLM startup logs have used both dict-style
        #   'tensor_parallel_size': 4
        # and repr/dataclass-style
        #   tensor_parallel_size=4
        # across releases. Support both.
        return first_match(
            rf"(?:['\"]?{re.escape(name)}['\"]?\s*[:=]\s*)(\d+)",
            logs,
        )

    tp_size = parse_int_config("tensor_parallel_size")
    pp_size = parse_int_config("pipeline_parallel_size")
    dp_size = parse_int_config("data_parallel_size")
    dp_local_size = parse_int_config("data_parallel_size_local")
    dcp_size = parse_int_config("decode_context_parallel_size")

    distributed_executor_backend = first_match(
        r"['\"]?distributed_executor_backend['\"]?\s*[:=]\s*['\"]?([A-Za-z0-9_-]+)",
        logs,
    )

    gpu_memory_utilization = first_match(
        r"'gpu_memory_utilization':\s*([0-9.]+)",
        logs,
    )

    served_model_name = first_match(
        r"'served_model_name':\s*\['([^']+)'\]",
        logs,
    )

    scheduler_class = first_match(
        r"'scheduler_cls':\s*'([^']+)'",
        logs,
    )

    kv_cache_size_tokens = first_match(
        r"GPU KV cache size:\s*([\d,]+)\s*tokens",
        logs,
    )

    kv_cache_memory_gib = first_match(
        r"(?:Available\s+)?KV cache(?: memory)?(?: size)?:\s*([0-9.]+)\s*GiB",
        logs,
        re.IGNORECASE,
    )

    model_load_memory_gib = first_match(
        r"Model loading took\s*([0-9.]+)\s*GiB memory",
        logs,
        re.IGNORECASE,
    )

    cuda_graph_pool_memory_gib = first_match(
        r"CUDA graph pool memory:\s*([0-9.]+)\s*GiB\s*\(actual\)",
        logs,
        re.IGNORECASE,
    )

    # vLLM 0.26/DFlash2 reports persistent CUDA-graph memory as:
    #   Graph capturing finished in 27 secs, took 1.47 GiB
    # rather than the older "CUDA graph pool memory: ..." wording.
    if cuda_graph_pool_memory_gib is None:
        cuda_graph_pool_memory_gib = first_match(
            r"Graph capturing finished[^\n]*?took\s*([0-9.]+)\s*GiB",
            logs,
            re.IGNORECASE,
        )

    # Newer vLLM worker summaries break the non-KV footprint into:
    # consumed memory (weights + non-torch), peak activation, and CUDAGraph.
    # "Consumed" overlaps model_load_memory_gib, so only the difference
    # between consumed and model load is treated as an additive bar segment.
    vllm_consumed_memory_gib = first_match(
        r"Actual usage is\s*([0-9.]+)\s*GiB\s*for consumed memory",
        logs,
        re.IGNORECASE,
    )

    peak_activation_memory_gib = first_match(
        r"([0-9.]+)\s*GiB\s*for peak activation",
        logs,
        re.IGNORECASE,
    )

    checkpoint_sizes_gib: list[float] = []
    for raw_size in re.findall(
        r"Checkpoint size:\s*([0-9.]+)\s*GiB",
        logs,
        re.IGNORECASE,
    ):
        size = float(raw_size)
        # TP workers may repeat equivalent messages on some vLLM versions.
        # Preserve first-seen ordering while removing duplicate sizes.
        if not any(abs(size - existing) < 1e-6 for existing in checkpoint_sizes_gib):
            checkpoint_sizes_gib.append(size)

    target_checkpoint_size_gib = (
        checkpoint_sizes_gib[0]
        if checkpoint_sizes_gib
        else None
    )
    speculative_checkpoint_size_gib = (
        checkpoint_sizes_gib[1]
        if len(checkpoint_sizes_gib) >= 2
        else None
    )

    dflash2_loaded = (
        "DFlash2DraftModel" in logs
        or "DFlash2Qwen3ForCausalLM" in logs
    )

    return {
        "version": version,
        "model_path": model_path,
        "served_model_name": served_model_name,
        "resolved_architecture": resolved_architecture,
        "max_model_len": (
            int(max_model_len)
            if max_model_len is not None
            else None
        ),
        "tensor_parallel_size": (
            int(tp_size)
            if tp_size is not None
            else None
        ),
        "pipeline_parallel_size": (
            int(pp_size)
            if pp_size is not None
            else 1
        ),
        "data_parallel_size": (
            int(dp_size)
            if dp_size is not None
            else 1
        ),
        "data_parallel_size_local": (
            int(dp_local_size)
            if dp_local_size is not None
            else None
        ),
        "decode_context_parallel_size": (
            int(dcp_size)
            if dcp_size is not None
            else 1
        ),
        "distributed_executor_backend": distributed_executor_backend,
        "gpu_memory_utilization": (
            float(gpu_memory_utilization)
            if gpu_memory_utilization is not None
            else None
        ),
        "scheduler_class": scheduler_class,
        "kv_cache_size_tokens": (
            int(kv_cache_size_tokens.replace(",", ""))
            if kv_cache_size_tokens
            else None
        ),
        "kv_cache_memory_gib_from_logs": (
            float(kv_cache_memory_gib)
            if kv_cache_memory_gib
            else None
        ),
        "model_load_memory_gib": (
            float(model_load_memory_gib)
            if model_load_memory_gib
            else None
        ),
        "cuda_graph_pool_memory_gib": (
            float(cuda_graph_pool_memory_gib)
            if cuda_graph_pool_memory_gib
            else None
        ),
        "vllm_consumed_memory_gib": (
            float(vllm_consumed_memory_gib)
            if vllm_consumed_memory_gib
            else None
        ),
        "peak_activation_memory_gib": (
            float(peak_activation_memory_gib)
            if peak_activation_memory_gib
            else None
        ),
        # Backwards-compatible alias for the primary/target checkpoint.
        "checkpoint_size_gib": target_checkpoint_size_gib,
        "target_checkpoint_size_gib": target_checkpoint_size_gib,
        "speculative_checkpoint_size_gib": speculative_checkpoint_size_gib,
        "dflash2_loaded": dflash2_loaded,
        "application_ready": (
            "Application startup complete" in logs
            or "Starting vLLM server on " in logs
        ),
        "engine_fatal_error": (
            "EngineCore encountered a fatal error" in logs
        ),
    }


class StartupLogCache:
    """TTL cache for the (expensive) full-container-log fetch + parse."""

    def __init__(self, ttl_seconds: float) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._parsed: dict[str, Any] = {}
        self._error: str | None = None
        self._fetched_at = 0.0

    def get(self) -> tuple[dict[str, Any], str | None]:
        with self._lock:
            if (
                self._parsed is not None
                and time.time() - self._fetched_at <= self._ttl
            ):
                return self._parsed, self._error

            parsed: dict[str, Any] = {}
            error: str | None = None
            try:
                logs = get_container_logs(
                    VLLM_CONTAINER_NAME,
                    tail=-1,
                )
                parsed = parse_vllm_logs(logs)
            except Exception as exc:
                parsed = {}
                error = (
                    f"Docker logs unavailable: "
                    f"{type(exc).__name__}: {exc}"
                )

            self._parsed = parsed
            self._error = error
            self._fetched_at = time.time()
            return parsed, error


_STARTUP_CACHE = StartupLogCache(STARTUP_LOG_TTL_SECONDS)


# ---------------------------------------------------------------------------
# NVML GPU memory
# ---------------------------------------------------------------------------

def get_gpu_memory_status() -> dict[str, Any]:
    """
    Return live physical GPU memory totals from NVML.

    Used memory is the device-wide value reported by NVML, matching the kind
    of total shown by nvidia-smi/nvtop. It may include allocations outside the
    vLLM process; those are intentionally absorbed into the derived "Other"
    category unless process-level accounting is later added.
    """

    if pynvml is None:
        raise RuntimeError(
            "pynvml is not installed; install package nvidia-ml-py"
        )

    pynvml.nvmlInit()

    try:
        device_count = pynvml.nvmlDeviceGetCount()
        devices: list[dict[str, Any]] = []

        for index in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)

            try:
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
            except Exception:
                name = f"GPU {index}"

            try:
                utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_utilization_percent = float(utilization.gpu)
                memory_utilization_percent = float(utilization.memory)
            except Exception:
                gpu_utilization_percent = None
                memory_utilization_percent = None

            devices.append(
                {
                    "index": index,
                    "name": str(name),
                    "total_bytes": int(memory.total),
                    "used_bytes": int(memory.used),
                    "free_bytes": int(memory.free),
                    "total_gib": round(memory.total / 1024**3, 6),
                    "used_gib": round(memory.used / 1024**3, 6),
                    "free_gib": round(memory.free / 1024**3, 6),
                    "gpu_utilization_percent": gpu_utilization_percent,
                    "memory_utilization_percent": memory_utilization_percent,
                }
            )

        return {
            "device_count": device_count,
            "devices": devices,
            "total_all_gpus_gib": round(
                sum(device["total_gib"] for device in devices),
                6,
            ),
            "used_all_gpus_gib": round(
                sum(device["used_gib"] for device in devices),
                6,
            ),
            "free_all_gpus_gib": round(
                sum(device["free_gib"] for device in devices),
                6,
            ),
        }
    finally:
        pynvml.nvmlShutdown()



# ---------------------------------------------------------------------------
# VRAM allocation breakdown (existing accounting, unchanged semantics)
# ---------------------------------------------------------------------------

def build_vram_breakdown(
    startup: dict[str, Any],
    kvwatch: dict[str, Any],
    gpu_memory: dict[str, Any],
) -> dict[str, Any]:
    """
    Combine static vLLM startup allocations with live NVML totals.

    Known categories:
      - model load
      - CUDA graph pool
      - reserved KV-cache pool

    Other/runtime overhead is the residual between live used VRAM and those
    known allocations. Free is read directly from NVML.
    """

    devices = gpu_memory.get("devices", [])
    if not devices:
        return {}

    cache = kvwatch.get("cache", {})
    parallelism = kvwatch.get("parallelism", {})
    tp_size = int(
        parallelism.get("tensor_parallel_size")
        or startup.get("tensor_parallel_size")
        or 1
    )
    pp_size = int(
        parallelism.get("pipeline_parallel_size")
        or startup.get("pipeline_parallel_size")
        or 1
    )
    dp_size = int(
        parallelism.get("data_parallel_size")
        or startup.get("data_parallel_size_local")
        or startup.get("data_parallel_size")
        or 1
    )

    # For a normal single-node/internal-DP deployment, local model workers are
    # TP x PP x DP. Clamp to what NVML can actually see so external/multi-node
    # DP configurations do not make the dashboard index nonexistent GPUs.
    worker_gpu_count = max(1, tp_size * pp_size * dp_size)
    visible_devices = devices[: min(len(devices), worker_gpu_count)]

    model_gib = startup.get("model_load_memory_gib")
    graph_gib = startup.get("cuda_graph_pool_memory_gib")
    vllm_consumed_gib = startup.get("vllm_consumed_memory_gib")
    peak_activation_gib = startup.get("peak_activation_memory_gib")
    kv_reserved_gib = (
        cache.get("total_cache_per_gpu_gib")
        or startup.get("kv_cache_memory_gib_from_logs")
    )

    model_gib = float(model_gib or 0.0)
    graph_gib = float(graph_gib or 0.0)
    vllm_consumed_gib = float(vllm_consumed_gib or 0.0)
    peak_activation_gib = float(peak_activation_gib or 0.0)
    kv_reserved_gib = float(kv_reserved_gib or 0.0)

    target_checkpoint_gib = float(
        startup.get("target_checkpoint_size_gib") or 0.0
    )
    speculative_checkpoint_gib = float(
        startup.get("speculative_checkpoint_size_gib") or 0.0
    )
    dflash2_loaded = bool(startup.get("dflash2_loaded"))

    # These are estimates, not allocator-level measurements. For TP serving the
    # checkpoint weights are approximately sharded across the TP workers.
    target_model_est_gib = (
        target_checkpoint_gib / tp_size
        if target_checkpoint_gib > 0.0 and tp_size > 0
        else 0.0
    )
    speculative_model_est_gib = (
        speculative_checkpoint_gib / tp_size
        if speculative_checkpoint_gib > 0.0 and tp_size > 0
        else 0.0
    )

    # vLLM's "Model loading took X GiB" is the measured combined model load.
    # Anything left after the checkpoint-derived target + draft estimates is
    # kept as model-related buffers/overhead rather than silently assigning it.
    estimated_weight_gib = target_model_est_gib + speculative_model_est_gib
    extra_model_gib = (
        max(0.0, model_gib - estimated_weight_gib)
        if estimated_weight_gib > 0.0
        else 0.0
    )
    model_split_available = (
        model_gib > 0.0
        and target_model_est_gib > 0.0
        and estimated_weight_gib <= model_gib + 1.0
    )

    # "Consumed memory (weights + non-torch)" overlaps the model-load figure.
    # Only the non-model remainder is additive.
    vllm_non_model_gib = (
        max(0.0, vllm_consumed_gib - model_gib)
        if vllm_consumed_gib > 0.0 and model_gib > 0.0
        else 0.0
    )

    # Peak activation is a profiling/high-water mark, not a guaranteed
    # persistent allocation. Keep it informational and do NOT add it to the
    # current physical VRAM bar.
    known_per_gpu_gib = (
        model_gib
        + vllm_non_model_gib
        + graph_gib
        + kv_reserved_gib
    )

    per_gpu: list[dict[str, Any]] = []

    for device in visible_devices:
        total_gib = float(device.get("total_gib", 0.0))
        used_gib = float(device.get("used_gib", 0.0))
        free_gib = float(device.get("free_gib", 0.0))

        # Clamp the residual to zero in case live figures fluctuate slightly
        # below the startup-derived allocations.
        other_gib = max(0.0, used_gib - known_per_gpu_gib)

        accounted_total = (
            known_per_gpu_gib
            + other_gib
            + free_gib
        )

        # NVML total and used/free may differ by tiny rounding amounts.
        rounding_adjustment = total_gib - accounted_total
        free_gib = max(0.0, free_gib + rounding_adjustment)

        per_gpu.append(
            {
                **device,
                "model_load_gib": round(model_gib, 6),
                "target_model_est_gib": round(target_model_est_gib, 6),
                "speculative_model_est_gib": round(speculative_model_est_gib, 6),
                "extra_model_gib": round(extra_model_gib, 6),
                "model_split_available": model_split_available,
                "dflash2_loaded": dflash2_loaded,
                "vllm_consumed_gib": round(vllm_consumed_gib, 6),
                "vllm_non_model_gib": round(vllm_non_model_gib, 6),
                "peak_activation_gib": round(peak_activation_gib, 6),
                "cuda_graph_gib": round(graph_gib, 6),
                "kv_reserved_gib": round(kv_reserved_gib, 6),
                "other_runtime_gib": round(other_gib, 6),
                "free_gib": round(free_gib, 6),
                "known_allocations_gib": round(
                    known_per_gpu_gib,
                    6,
                ),
            }
        )

    def summed(key: str) -> float:
        return round(
            sum(float(device.get(key, 0.0)) for device in per_gpu),
            6,
        )

    return {
        "per_gpu": per_gpu,
        "worker_gpu_count": len(per_gpu),
        "parallelism": {
            "tensor_parallel_size": tp_size,
            "pipeline_parallel_size": pp_size,
            "data_parallel_size": dp_size,
        },
        "average_per_gpu": {
            "total_gib": round(
                summed("total_gib") / len(per_gpu),
                6,
            ),
            "used_gib": round(
                summed("used_gib") / len(per_gpu),
                6,
            ),
            "model_load_gib": model_gib,
            "target_model_est_gib": target_model_est_gib,
            "speculative_model_est_gib": speculative_model_est_gib,
            "extra_model_gib": extra_model_gib,
            "model_split_available": model_split_available,
            "dflash2_loaded": dflash2_loaded,
            "vllm_consumed_gib": vllm_consumed_gib,
            "vllm_non_model_gib": vllm_non_model_gib,
            "peak_activation_gib": peak_activation_gib,
            "cuda_graph_gib": graph_gib,
            "kv_reserved_gib": kv_reserved_gib,
            "other_runtime_gib": round(
                summed("other_runtime_gib") / len(per_gpu),
                6,
            ),
            "free_gib": round(
                summed("free_gib") / len(per_gpu),
                6,
            ),
        },
        "worker_total": {
            "total_gib": summed("total_gib"),
            "used_gib": summed("used_gib"),
            "model_load_gib": summed("model_load_gib"),
            "target_model_est_gib": summed("target_model_est_gib"),
            "speculative_model_est_gib": summed("speculative_model_est_gib"),
            "extra_model_gib": summed("extra_model_gib"),
            "vllm_consumed_gib": summed("vllm_consumed_gib"),
            "vllm_non_model_gib": summed("vllm_non_model_gib"),
            "peak_activation_gib": summed("peak_activation_gib"),
            "cuda_graph_gib": summed("cuda_graph_gib"),
            "kv_reserved_gib": summed("kv_reserved_gib"),
            "other_runtime_gib": summed("other_runtime_gib"),
            "free_gib": summed("free_gib"),
        },
    }


# ---------------------------------------------------------------------------
# Request flattening (active + waiting)
# ---------------------------------------------------------------------------

def _request_dp_rank(request: dict[str, Any]) -> int | None:
    """Read a DP/engine rank if KVWatch has attached one to a request."""

    for key in (
        "dp_rank",
        "data_parallel_rank",
        "engine",
        "engine_index",
    ):
        value = request.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)

    return None


def collect_kvwatch_requests(
    kvwatch: dict[str, Any],
) -> list[tuple[int | None, str, dict[str, Any]]]:
    """
    Flatten request state from either the legacy single-snapshot shape or a
    DP-aware ``replicas`` shape.

    Supported future shape:
      {"replicas": {"0": {"requests": {...}}, "1": {"requests": {...}}}}

    The current legacy shape also becomes fully sortable as soon as KVWatch
    adds ``dp_rank`` (or ``data_parallel_rank``/``engine``) to each request.
    """

    flattened: list[tuple[int | None, str, dict[str, Any]]] = []
    replicas = kvwatch.get("replicas")

    if isinstance(replicas, dict):
        for raw_rank, replica in replicas.items():
            if not isinstance(replica, dict):
                continue
            try:
                rank = int(raw_rank)
            except (TypeError, ValueError):
                rank = None

            replica_requests = replica.get("requests", {})
            if not isinstance(replica_requests, dict):
                continue

            for request_id, raw_request in replica_requests.items():
                request = dict(raw_request) if isinstance(raw_request, dict) else {}
                if rank is not None:
                    request.setdefault("dp_rank", rank)
                flattened.append((rank, str(request_id), request))

        return flattened

    requests = kvwatch.get("requests", {})
    if not isinstance(requests, dict):
        return flattened

    for request_id, raw_request in requests.items():
        request = dict(raw_request) if isinstance(raw_request, dict) else {}
        flattened.append((_request_dp_rank(request), str(request_id), request))

    return flattened


def collect_waiting_requests(
    kvwatch: dict[str, Any],
) -> list[tuple[int | None, dict[str, Any]]]:
    """
    Flatten the scheduler waiting-queue view added by newer KVWatch builds.

    Waiting requests hold no KV blocks, so they are not part of the
    block-holding ``requests`` map. Old builds simply do not carry the field;
    the dashboard then marks the waiting view as not instrumented.
    """

    flattened: list[tuple[int | None, dict[str, Any]]] = []
    replicas = kvwatch.get("replicas")

    if isinstance(replicas, dict):
        for raw_rank, replica in replicas.items():
            if not isinstance(replica, dict):
                continue
            try:
                rank = int(raw_rank)
            except (TypeError, ValueError):
                rank = None
            waiting = replica.get("waiting_requests", [])
            if not isinstance(waiting, list):
                continue
            for item in waiting:
                if isinstance(item, dict):
                    record = dict(item)
                    if rank is not None:
                        record.setdefault("dp_rank", rank)
                    flattened.append((rank, record))
        return flattened

    waiting = kvwatch.get("waiting_requests", [])
    if isinstance(waiting, list):
        for item in waiting:
            if isinstance(item, dict):
                flattened.append((_request_dp_rank(item), dict(item)))

    return flattened


def waiting_view_available(kvwatch: dict[str, Any]) -> bool:
    """True when the snapshot build reports waiting-queue records."""
    if "waiting_requests" in kvwatch:
        return True
    replicas = kvwatch.get("replicas")
    if isinstance(replicas, dict):
        return any(
            isinstance(replica, dict)
            and "waiting_requests" in replica
            for replica in replicas.values()
        )
    return False


def lifecycle_available(kvwatch: dict[str, Any]) -> bool:
    """True when per-request lifecycle fields (state/age) are reported."""
    for _rank, _request_id, request in collect_kvwatch_requests(kvwatch):
        if "state" in request:
            return True
    return False


# ---------------------------------------------------------------------------
# DP replica status
# ---------------------------------------------------------------------------

def build_dp_replica_status(
    startup: dict[str, Any],
    kvwatch: dict[str, Any],
    metrics: dict[str, Any],
    gpu_memory: dict[str, Any],
    vram_breakdown: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Build a per-data-parallel-rank view for a normal local/internal-DP launch.

    vLLM launches one core engine per DP rank. Each local DP engine owns
    TP x PP worker GPUs. For a single-node MP launch the local worker ordering
    is contiguous, so TP=2, DP=2 maps as rank 0 -> GPUs 0/1 and rank 1 -> 2/3
    in the dashboard's visible-device order.
    """

    parallelism = kvwatch.get("parallelism", {})
    tp_size = int(
        parallelism.get("tensor_parallel_size")
        or startup.get("tensor_parallel_size")
        or 1
    )
    pp_size = int(
        parallelism.get("pipeline_parallel_size")
        or startup.get("pipeline_parallel_size")
        or 1
    )
    dp_size = int(
        parallelism.get("data_parallel_size")
        or startup.get("data_parallel_size_local")
        or startup.get("data_parallel_size")
        or 1
    )

    if dp_size <= 1:
        return []

    gpus_per_replica = max(1, tp_size * pp_size)
    per_gpu = vram_breakdown.get("per_gpu") or gpu_memory.get("devices", [])
    engine_metrics = metrics.get("engines", {}) if isinstance(metrics, dict) else {}
    ranked_requests = collect_kvwatch_requests(kvwatch)

    replicas: list[dict[str, Any]] = []

    for rank in range(dp_size):
        start = rank * gpus_per_replica
        replica_gpus = per_gpu[start:start + gpus_per_replica]
        replica_metrics = engine_metrics.get(str(rank), {})
        request_ids = [
            request_id
            for request_rank, request_id, _request in ranked_requests
            if request_rank == rank
        ]

        def average_numeric(key: str) -> float | None:
            values = [
                float(gpu[key])
                for gpu in replica_gpus
                if isinstance(gpu.get(key), (int, float))
            ]
            if not values:
                return None
            return sum(values) / len(values)

        def sum_numeric(key: str) -> float | None:
            values = [
                float(gpu[key])
                for gpu in replica_gpus
                if isinstance(gpu.get(key), (int, float))
            ]
            if not values:
                return None
            return sum(values)

        replicas.append(
            {
                "rank": rank,
                "engine": rank,
                "gpu_indices": [gpu.get("index") for gpu in replica_gpus],
                "gpu_names": [gpu.get("name") for gpu in replica_gpus],
                "running": int(round(replica_metrics.get("num_requests_running", 0.0))),
                "waiting": int(round(replica_metrics.get("num_requests_waiting", 0.0))),
                "waiting_capacity": int(round(replica_metrics.get("waiting_capacity", 0.0))),
                "waiting_deferred": int(round(replica_metrics.get("waiting_deferred", 0.0))),
                "kv_cache_usage_percent": round(
                    float(replica_metrics.get("kv_cache_usage_perc", 0.0)) * 100.0,
                    6,
                ),
                "gpu_utilization_percent_avg": average_numeric(
                    "gpu_utilization_percent"
                ),
                "memory_utilization_percent_avg": average_numeric(
                    "memory_utilization_percent"
                ),
                "vram_used_gib_avg": average_numeric("used_gib"),
                "vram_total_gib_avg": average_numeric("total_gib"),
                "vram_free_gib_avg": average_numeric("free_gib"),
                "vram_used_gib_total": sum_numeric("used_gib"),
                "vram_total_gib_total": sum_numeric("total_gib"),
                "vram_free_gib_total": sum_numeric("free_gib"),
                "model_load_gib_avg": average_numeric("model_load_gib"),
                "target_model_est_gib_avg": average_numeric("target_model_est_gib"),
                "speculative_model_est_gib_avg": average_numeric("speculative_model_est_gib"),
                "extra_model_gib_avg": average_numeric("extra_model_gib"),
                "vllm_consumed_gib_avg": average_numeric("vllm_consumed_gib"),
                "vllm_non_model_gib_avg": average_numeric("vllm_non_model_gib"),
                "peak_activation_gib_avg": average_numeric("peak_activation_gib"),
                "cuda_graph_gib_avg": average_numeric("cuda_graph_gib"),
                "kv_reserved_gib_avg": average_numeric("kv_reserved_gib"),
                "other_runtime_gib_avg": average_numeric("other_runtime_gib"),
                "gpus": replica_gpus,
                "request_ids": request_ids,
                "request_ids_available": bool(request_ids) or not ranked_requests,
                "gpus_per_replica": gpus_per_replica,
            }
        )

    return replicas


# ---------------------------------------------------------------------------
# Multi-rank snapshot merge
# ---------------------------------------------------------------------------

def merge_kvwatch_snapshots(
    snapshots: dict[int, dict[str, Any]],
    startup: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Merge independent DP-rank KVWatch snapshots into one dashboard view."""

    if not snapshots:
        return {}

    # All local DP replicas should have the same cache layout. Use the most
    # occupied snapshot as the representative top-level cache object so the
    # legacy/global cards remain conservative, while keeping every raw snapshot
    # under ``replicas`` for request-level/rank-level display.
    def usage(item: tuple[int, dict[str, Any]]) -> float:
        cache = item[1].get("cache", {})
        value = cache.get("physical_usage_percent", 0.0)
        return float(value) if isinstance(value, (int, float)) else 0.0

    ordered = sorted(snapshots.items())
    _representative_rank, representative = max(ordered, key=usage)
    merged = json.loads(json.dumps(representative))

    merged["replicas"] = {
        str(rank): snapshot for rank, snapshot in ordered
    }

    # The combined object itself is not one engine/rank. Individual snapshots
    # retain these fields under replicas.
    merged.pop("dp_rank", None)
    merged.pop("data_parallel_rank", None)
    merged.pop("engine", None)
    merged.pop("engine_index", None)
    merged.pop("kvwatch_port", None)

    merged["parallelism"] = {
        **(merged.get("parallelism", {}) if isinstance(merged.get("parallelism"), dict) else {}),
        "tensor_parallel_size": int(
            startup.get("tensor_parallel_size")
            or merged.get("parallelism", {}).get("tensor_parallel_size", 1)
            or 1
        ),
        "pipeline_parallel_size": int(
            startup.get("pipeline_parallel_size")
            or merged.get("parallelism", {}).get("pipeline_parallel_size", 1)
            or 1
        ),
        "data_parallel_size": int(
            startup.get("data_parallel_size_local")
            or startup.get("data_parallel_size")
            or len(snapshots)
            or 1
        ),
    }

    if metrics:
        merged["active_request_count"] = int(
            round(metrics.get("num_requests_running", 0.0))
        )
        merged["waiting_request_count"] = int(
            round(metrics.get("num_requests_waiting", 0.0))
        )
        merged["waiting_by_reason"] = {
            "capacity": int(round(metrics.get("waiting_capacity", 0.0))),
            "deferred": int(round(metrics.get("waiting_deferred", 0.0))),
        }
    else:
        merged["active_request_count"] = sum(
            int(snapshot.get("active_request_count", 0) or 0)
            for snapshot in snapshots.values()
        )

    timestamps = [
        float(snapshot["updated_at_unix"])
        for snapshot in snapshots.values()
        if isinstance(snapshot.get("updated_at_unix"), (int, float))
    ]
    if timestamps:
        # Oldest rank determines the top-level freshness warning.
        merged["updated_at_unix"] = min(timestamps)

    merged["runtime_source"] = (
        "kvwatch-multi" if len(snapshots) > 1 else "kvwatch"
    )
    merged["kvwatch_endpoint_count"] = len(snapshots)

    if any(snapshot.get("status") == "error" for snapshot in snapshots.values()):
        merged["status"] = "partial"
    elif all(snapshot.get("status") == "idle" for snapshot in snapshots.values()):
        merged["status"] = "idle"
    else:
        merged["status"] = "ok"

    return merged


# ---------------------------------------------------------------------------
# KV-cache display scopes
# ---------------------------------------------------------------------------

def compute_kv_scopes(
    startup: dict[str, Any],
    kvwatch: dict[str, Any],
    metrics: dict[str, Any],
    dp_replicas: list[dict[str, Any]],
    vram_breakdown: dict[str, Any],
) -> dict[str, Any]:
    """
    One authoritative set of KV-cache pressure numbers for the three display
    scopes: per-GPU, one TP group, and the local worker aggregate.

    DP>1: per-replica KV pools are independent, so the per-GPU/TP views show
    the most-loaded replica (labeled as such); the worker aggregate sums each
    replica's pool separately instead of adding percentages.
    DP=1: all three scopes describe the same deployment; per-GPU and TP group
    are related by tensor_parallel_size, and the aggregate equals
    per-GPU x worker GPU count.
    """

    cache = kvwatch.get("cache", {})
    parallelism = kvwatch.get("parallelism", {})

    tp_size = int(
        parallelism.get("tensor_parallel_size")
        or startup.get("tensor_parallel_size")
        or 1
    )
    pp_size = int(
        parallelism.get("pipeline_parallel_size")
        or startup.get("pipeline_parallel_size")
        or 1
    )
    dp_size = int(
        parallelism.get("data_parallel_size")
        or startup.get("data_parallel_size")
        or 1
    )

    vram_avg = vram_breakdown.get("average_per_gpu", {})
    worker_gpu_count = int(
        vram_breakdown.get("worker_gpu_count")
        or max(1, tp_size * pp_size * dp_size)
    )

    usage_percent = cache.get("physical_usage_percent")
    total_per_gpu_gib = cache.get("total_cache_per_gpu_gib")
    used_per_gpu_gib = cache.get("used_cache_per_gpu_gib")
    free_per_gpu_gib = cache.get("free_cache_per_gpu_gib")
    total_tp_gib = cache.get("total_cache_tp_gib")
    used_tp_gib = cache.get("used_cache_tp_gib")
    free_tp_gib = cache.get("free_cache_tp_gib")
    total_blocks = cache.get("total_physical_blocks")
    used_blocks = cache.get("used_physical_blocks")

    runtime_source = str(kvwatch.get("runtime_source", "kvwatch"))

    # Reserved pool size per GPU: prefer the KVWatch layout, fall back to the
    # vLLM startup log figure (and the vram breakdown carries that fallback
    # too). Both are the same quantity.
    reserved_per_gpu_gib = _num(
        total_per_gpu_gib
        or vram_avg.get("kv_reserved_gib")
    )
    reserved_tp_gib = _num(total_tp_gib)
    if reserved_tp_gib is None and reserved_per_gpu_gib is not None:
        reserved_tp_gib = reserved_per_gpu_gib * tp_size

    dp_mode = dp_size > 1

    # Most-loaded replica signal under DP (per-engine gauges are independent).
    if dp_mode and isinstance(metrics.get("engines"), dict):
        engine_usages = [
            float(engine.get("kv_cache_usage_perc", 0.0))
            for engine in metrics["engines"].values()
            if isinstance(engine, dict)
        ]
        if engine_usages:
            usage_percent = max(engine_usages) * 100.0
            scope_label = "Most-loaded DP replica (independent KV pools)"
        else:
            scope_label = "Representative replica (per-engine metrics unavailable)"
    else:
        scope_label = (
            "Per-GPU shard of the TP group"
            if tp_size > 1
            else "Single worker GPU"
        )

    if usage_percent is None:
        usage_fraction: float | None = None
    else:
        usage_fraction = max(0.0, min(float(usage_percent) / 100.0, 1.0))

    # Per-GPU view.
    per_gpu_used: float | None
    per_gpu_free: float | None
    per_gpu_usage: float | None

    if usage_fraction is not None and reserved_per_gpu_gib is not None:
        per_gpu_used = reserved_per_gpu_gib * usage_fraction
        per_gpu_free = max(0.0, reserved_per_gpu_gib - per_gpu_used)
    else:
        per_gpu_used = _num(used_per_gpu_gib)
        per_gpu_free = _num(free_per_gpu_gib)

    per_gpu_usage = usage_percent

    per_gpu_used_blocks = (
        int(round(float(total_blocks) * usage_fraction))
        if usage_fraction is not None
        and isinstance(total_blocks, (int, float))
        else _int_or_none(used_blocks)
    )

    # TP-group view.
    if usage_fraction is not None and reserved_tp_gib is not None:
        tp_used = reserved_tp_gib * usage_fraction
        tp_free = max(0.0, reserved_tp_gib - tp_used)
    else:
        tp_used = _num(used_tp_gib)
        tp_free = _num(free_tp_gib)

    if dp_mode:
        tp_scope_label = (
            f"Most-loaded DP replica · across TP={tp_size} "
            f"(DP={dp_size}, pools independent)"
        )
    else:
        tp_scope_label = f"Across TP={tp_size}; PP={pp_size}"

    # Local worker aggregate: sum the independently allocated pools of every
    # local model-worker GPU.
    if dp_mode and dp_replicas:
        worker_reserved = 0.0
        worker_used = 0.0
        for replica in dp_replicas:
            replica_reserved_per_gpu = _num(
                replica.get("kv_reserved_gib_avg")
            )
            if replica_reserved_per_gpu is None:
                replica_reserved_per_gpu = reserved_per_gpu_gib or 0.0
            replica_gpu_count = int(
                replica.get("gpus_per_replica")
                or max(1, tp_size * pp_size)
            )
            replica_usage = max(
                0.0,
                min(float(replica.get("kv_cache_usage_percent") or 0.0) / 100.0, 1.0),
            )
            replica_reserved_total = replica_reserved_per_gpu * replica_gpu_count
            worker_reserved += replica_reserved_total
            worker_used += replica_reserved_total * replica_usage
        worker_scope_label = (
            f"Sum of {dp_size} independent replica pools "
            f"across {worker_gpu_count} worker GPUs"
        )
    else:
        base = per_gpu_used if per_gpu_used is not None else 0.0
        worker_reserved = (reserved_per_gpu_gib or 0.0) * worker_gpu_count
        worker_used = base * worker_gpu_count
        worker_scope_label = f"Per-GPU x {worker_gpu_count} worker GPUs"

    def scope(
        used: float | None,
        total: float | None,
        free: float | None,
        usage: float | None,
        label: str,
        blocks: int | None = None,
    ) -> dict[str, Any]:
        return {
            "used_gib": used,
            "total_gib": total,
            "free_gib": free,
            "usage_percent": usage,
            "used_blocks": blocks,
            "total_blocks": (
                _int_or_none(total_blocks) if blocks is not None else None
            ),
            "scope_label": label,
            "source": runtime_source,
        }

    return {
        "per_gpu": scope(
            per_gpu_used,
            reserved_per_gpu_gib,
            per_gpu_free,
            per_gpu_usage,
            scope_label,
            per_gpu_used_blocks,
        ),
        "tp_group": scope(
            tp_used,
            reserved_tp_gib,
            tp_free,
            usage_percent,
            tp_scope_label,
        ),
        "worker": scope(
            worker_used,
            worker_reserved,
            max(0.0, worker_reserved - worker_used),
            (
                worker_used / worker_reserved * 100.0
                if worker_reserved > 0
                else 0.0
            ),
            worker_scope_label,
        ),
    }


# ---------------------------------------------------------------------------
# In-process history (server-side ring buffer)
# ---------------------------------------------------------------------------

class HistoryStore:
    """
    Bounded ring buffer of status samples kept in the dashboard process.

    This is the dashboard's own instrumentation: it turns the point-in-time
    /api/status into time series (history charts, windowed rates and
    percentiles) without any changes to vLLM or the KVWatch scheduler.
    """

    def __init__(
        self,
        max_points: int = HISTORY_MAX_POINTS,
        min_interval: float = HISTORY_INTERVAL_SECONDS,
    ) -> None:
        self._lock = threading.Lock()
        self._points: list[dict[str, Any]] = []
        self._max_points = max(10, max_points)
        self._min_interval = max(0.5, min_interval)
        self._last_sample_at = 0.0
        self._started_at = time.time()

    def sample(self, now: float, point: dict[str, Any]) -> bool:
        with self._lock:
            if now - self._last_sample_at < self._min_interval:
                return False
            self._last_sample_at = now
            self._points.append(point)
            if len(self._points) > self._max_points:
                del self._points[: len(self._points) - self._max_points]
            return True

    def points(self, since: float | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if since is None:
                return list(self._points)
            return [p for p in self._points if p.get("t", 0.0) >= since]

    def latest(self) -> dict[str, Any] | None:
        with self._lock:
            return self._points[-1] if self._points else None

    def info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "samples": len(self._points),
                "started_unix": self._started_at,
                "oldest_unix": self._points[0]["t"] if self._points else None,
                "newest_unix": self._points[-1]["t"] if self._points else None,
                "max_points": self._max_points,
                "interval_seconds": self._min_interval,
            }


HISTORY = HistoryStore()


def build_history_point(
    now: float,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Reduce one combined status into a compact, series-friendly sample."""

    metrics = data.get("metrics", {})
    gpu_memory = data.get("gpu_memory", {})
    kv_scope = data.get("kv_scope", {})
    worker = kv_scope.get("worker", {})
    per_gpu = kv_scope.get("per_gpu", {})

    gpus = []
    for device in gpu_memory.get("devices", []):
        gpus.append(
            {
                "i": device.get("index"),
                "u": device.get("gpu_utilization_percent"),
                "m": device.get("memory_utilization_percent"),
                "v": device.get("used_gib"),
                "f": device.get("free_gib"),
            }
        )

    return {
        "t": now,
        "running": int(round(metrics.get("num_requests_running", 0.0))),
        "waiting": int(round(metrics.get("num_requests_waiting", 0.0))),
        "waiting_capacity": int(round(metrics.get("waiting_capacity", 0.0))),
        "waiting_deferred": int(round(metrics.get("waiting_deferred", 0.0))),
        "kv_usage_percent": per_gpu.get("usage_percent"),
        "kv_used_gib": worker.get("used_gib"),
        "kv_reserved_gib": worker.get("total_gib"),
        "gpus": gpus,
        "counters": dict(metrics.get("counters", {})),
        "spec_position_series": metrics.get("spec_position_series", {}),
        "request_success": dict(metrics.get("request_success", {})),
        "histograms": serialize_histograms(metrics.get("histograms", {})),
    }


# ---------------------------------------------------------------------------
# Windowed performance statistics
# ---------------------------------------------------------------------------

def _points_for_window(
    points: list[dict[str, Any]],
    now: float,
    window_seconds: float,
) -> list[dict[str, Any]]:
    """Points inside the window, plus one anchor point just before it."""

    cutoff = now - window_seconds
    selected = [p for p in points if p.get("t", 0.0) >= cutoff]
    if selected and points:
        anchor = None
        for point in reversed(points):
            if point.get("t", 0.0) < cutoff:
                anchor = point
                break
        if anchor is None and points[0].get("t", 0.0) < selected[0].get("t", 0.0):
            anchor = points[0]
        if anchor is not None:
            return [anchor, *selected]
    return selected


def _counter_delta(
    points: list[dict[str, Any]],
    name: str,
) -> tuple[float | None, float | None]:
    """(delta, elapsed_seconds) for a cumulative counter over the points."""

    if len(points) < 2:
        return None, None
    first = points[0].get("counters", {}).get(name)
    last = points[-1].get("counters", {}).get(name)
    if first is None or last is None:
        return None, None
    delta = float(last) - float(first)
    if delta < 0:
        # Counter reset (vLLM restart); the window straddles a restart.
        return None, None
    elapsed = float(points[-1]["t"]) - float(points[0]["t"])
    return delta, (elapsed if elapsed > 0 else None)


def _latency_stats(
    points: list[dict[str, Any]],
    name: str,
) -> dict[str, Any] | None:
    """p50/p95/mean/count for one histogram over the window."""

    oldest = points[0].get("histograms", {}).get(name) if points else None
    latest = points[-1].get("histograms", {}).get(name) if points else None
    delta = histogram_delta(latest, oldest)

    if delta is None:
        return None

    buckets = delta["buckets"]
    count = delta["count"]
    return {
        "p50": histogram_quantile(buckets, count, 0.50),
        "p95": histogram_quantile(buckets, count, 0.95),
        "mean": (delta["sum"] / count) if count > 0 else None,
        "count": count,
    }


def _distribution(
    points: list[dict[str, Any]],
    name: str,
) -> list[list[Any]] | None:
    """Non-cumulative per-window bucket counts for one histogram."""

    oldest = points[0].get("histograms", {}).get(name) if points else None
    latest = points[-1].get("histograms", {}).get(name) if points else None
    delta = histogram_delta(latest, oldest)
    if delta is None:
        return None
    return [
        [le, count]
        for le, count in delta["buckets"]
        if le is not None and count > 0
    ]


def compute_position_acceptance(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pool matched engine/model counter deltas; missing/reset series stay unavailable."""
    series = [p.get("spec_position_series", {}) for p in points]
    positions = sorted({int(pos) for snapshot in series for entry in snapshot.values()
                        for pos in entry.get("positions", {})})
    result = []
    for position in positions:
        accepted = drafts = 0.0
        valid = len(series) >= 2 and bool(series[0])
        for before, after in zip(series, series[1:]):
            if set(before) != set(after) or not before:
                valid = False
                break
            for key in before:
                a, b = before[key], after[key]
                values = (a.get("drafts"), b.get("drafts"),
                          a.get("positions", {}).get(str(position)),
                          b.get("positions", {}).get(str(position)))
                if any(v is None for v in values):
                    valid = False
                    break
                da, db, aa, ab = values
                if db < da or ab < aa:
                    valid = False
                    break
                drafts += db - da
                accepted += ab - aa
            if not valid:
                break
        result.append({"position": position, "accepted": int(accepted) if valid else None,
                       "drafts": int(drafts) if valid else None,
                       "rate": accepted / drafts if valid and drafts > 0 and accepted <= drafts else None})
    return result


def compute_performance(
    points: list[dict[str, Any]],
    now: float,
    window_seconds: float,
    active_only: bool = False,
) -> dict[str, Any]:
    """All user-facing performance stats for one explicit time window."""

    window_points = _points_for_window(points, now, window_seconds)
    if active_only:
        out = compute_performance(points, now, window_seconds)
        active_seconds = 0.0
        active_intervals = 0
        totals = {"generation_tokens": 0.0, "prompt_tokens": 0.0, "completions": 0.0}
        valid = {key: True for key in totals}
        for before, after in zip(window_points, window_points[1:]):
            dt = after["t"] - before["t"]
            if dt <= 0 or dt > max(10.0, HISTORY_INTERVAL_SECONDS * 3):
                continue
            output, _ = _counter_delta([before, after], "generation_tokens")
            prompt, _ = _counter_delta([before, after], "prompt_tokens")
            first = before.get("request_success", {})
            last = after.get("request_success", {})
            completions = sum(last.values()) - sum(first.values()) if first and last else None
            if completions is not None and completions < 0:
                completions = None
            # Include boundary intervals and requests that finish between polls.
            # Running requests with zero output still count as active time.
            active = ((before.get("running") or 0) > 0
                      or (after.get("running") or 0) > 0
                      or (output or 0) > 0 or (prompt or 0) > 0
                      or (completions or 0) > 0)
            if not active:
                continue
            active_seconds += dt
            active_intervals += 1
            for key, value in (("generation_tokens", output), ("prompt_tokens", prompt),
                               ("completions", completions)):
                if value is None:
                    valid[key] = False
                else:
                    totals[key] += value
        for field, key in (("output_tokens_per_sec", "generation_tokens"),
                           ("input_tokens_per_sec", "prompt_tokens"),
                           ("completions_per_sec", "completions")):
            out[field] = totals[key] / active_seconds if active_seconds > 0 and valid[key] else None
        out["active_seconds"] = active_seconds
        out["active_intervals"] = active_intervals
        return out
    elapsed = (
        float(window_points[-1]["t"]) - float(window_points[0]["t"])
        if len(window_points) >= 2
        else None
    )

    out: dict[str, Any] = {
        "window_seconds": window_seconds,
        "samples": len(window_points),
        "elapsed_seconds": elapsed,
        "output_tokens_per_sec": None,
        "input_tokens_per_sec": None,
        "completions_per_sec": None,
        "completed_requests": None,
        "failed_requests": None,
        "aborted_requests": None,
        "preemptions": None,
        "ttft": None,
        "itl": None,
        "tpot": None,
        "e2e_latency": None,
        "queue_time": None,
        "prefill_time": None,
        "decode_time": None,
        "prefix_cache": None,
        "spec_decode": None,
        "prompt_token_distribution": None,
        "generation_token_distribution": None,
        "spec_positions": compute_position_acceptance(window_points),
    }

    if len(window_points) < 2 or elapsed is None or elapsed <= 0:
        return out

    def rate(counter_name: str) -> float | None:
        delta, dt = _counter_delta(window_points, counter_name)
        if delta is None or dt is None:
            return None
        return delta / dt

    out["output_tokens_per_sec"] = rate("generation_tokens")
    out["input_tokens_per_sec"] = rate("prompt_tokens")

    # request_success is stored per finished_reason; total completions is the
    # sum of all reasons.
    first_success = window_points[0].get("request_success", {})
    last_success = window_points[-1].get("request_success", {})
    total_first = sum(v for v in first_success.values())
    total_last = sum(v for v in last_success.values())
    if total_last < total_first:
        # restart straddle
        out["completed_requests"] = None
        out["completions_per_sec"] = None
        out["failed_requests"] = None
        out["aborted_requests"] = None
    else:
        out["completed_requests"] = int(total_last - total_first)
        out["completions_per_sec"] = (total_last - total_first) / elapsed

    def success_delta(reasons: tuple[str, ...]) -> int | None:
        first_sum = sum(
            first_success.get(r, 0.0) for r in reasons
        )
        last_sum = sum(last_success.get(r, 0.0) for r in reasons)
        if last_sum < first_sum:
            return None
        return int(last_sum - first_sum)

    out["failed_requests"] = success_delta(("error",))
    out["aborted_requests"] = success_delta(("abort",))

    preemption_delta, _dt = _counter_delta(window_points, "num_preemptions")
    out["preemptions"] = int(preemption_delta) if preemption_delta is not None else None

    out["ttft"] = _latency_stats(window_points, "time_to_first_token_seconds")
    out["itl"] = _latency_stats(window_points, "inter_token_latency_seconds")
    out["tpot"] = _latency_stats(
        window_points,
        "request_time_per_output_token_seconds",
    )
    out["e2e_latency"] = _latency_stats(window_points, "e2e_request_latency_seconds")
    out["queue_time"] = _latency_stats(window_points, "request_queue_time_seconds")
    out["prefill_time"] = _latency_stats(window_points, "request_prefill_time_seconds")
    out["decode_time"] = _latency_stats(window_points, "request_decode_time_seconds")

    query_delta, _qdt = _counter_delta(window_points, "prefix_cache_queries")
    hit_delta, _hdt = _counter_delta(window_points, "prefix_cache_hits")
    if query_delta is not None and hit_delta is not None:
        out["prefix_cache"] = {
            "queries": int(query_delta),
            "hits": int(hit_delta),
            "hit_rate": (hit_delta / query_delta) if query_delta > 0 else None,
        }

    drafts_delta, _ddt = _counter_delta(window_points, "spec_decode_num_drafts")
    draft_tokens_delta, _tdt = _counter_delta(window_points, "spec_decode_num_draft_tokens")
    accepted_delta, _adt = _counter_delta(window_points, "spec_decode_num_accepted_tokens")
    if drafts_delta is not None and drafts_delta > 0:
        out["spec_decode"] = {
            "drafts": int(drafts_delta),
            "draft_tokens": (
                int(draft_tokens_delta) if draft_tokens_delta is not None else None
            ),
            "accepted_tokens": (
                int(accepted_delta) if accepted_delta is not None else None
            ),
            "acceptance_rate": (
                accepted_delta / draft_tokens_delta
                if accepted_delta is not None
                and draft_tokens_delta
                and draft_tokens_delta > 0
                else None
            ),
            "accepted_tokens_per_draft": (
                accepted_delta / drafts_delta
                if accepted_delta is not None
                else None
            ),
        }

    out["prompt_token_distribution"] = _distribution(
        window_points,
        "request_prompt_tokens",
    )
    out["generation_token_distribution"] = _distribution(
        window_points,
        "request_generation_tokens",
    )

    return out


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

def compute_alerts(
    data: dict[str, Any],
    history_points: list[dict[str, Any]],
    now: float,
) -> list[dict[str, Any]]:
    """
    Rule-based alerts with explicit evidence.

    Severity levels: critical / warning / info. A high physical-VRAM reading
    by itself is NOT an alert (it is the expected steady state of
    --gpu-memory-utilization serving); VRAM only appears in evidence alongside
    concrete pressure signals.
    """

    alerts: list[dict[str, Any]] = []
    startup = data.get("startup", {})
    metrics = data.get("metrics", {})
    errors = data.get("errors", [])
    kvwatch = data.get("kvwatch", {})
    gpu_memory = data.get("gpu_memory", {})
    kv_scope = data.get("kv_scope", {})

    def add(
        alert_id: str,
        severity: str,
        title: str,
        detail: str,
        evidence: list[str],
        tab: str = "diagnostics",
        anchor: str = "",
    ) -> None:
        alerts.append(
            {
                "id": alert_id,
                "severity": severity,
                "title": title,
                "detail": detail,
                "evidence": evidence,
                "tab": tab,
                "anchor": anchor,
            }
        )

    # --- service state -------------------------------------------------
    if startup and not startup.get("application_ready"):
        add(
            "service_not_ready",
            "critical",
            "vLLM server not ready",
            "No 'Application startup complete' found in the container logs. "
            "The model may still be loading or the engine may have failed.",
            [
                "startup log marker missing",
            ],
            tab="deep-dive",
            anchor="dd-topology",
        )

    if startup.get("engine_fatal_error"):
        add(
            "engine_fatal",
            "critical",
            "Engine fatal error in logs",
            "vLLM logged 'EngineCore encountered a fatal error'. The engine is "
            "likely dead or restarting.",
            ["EngineCore encountered a fatal error"],
            tab="deep-dive",
            anchor="dd-topology",
        )

    if "vLLM metrics unavailable" in " | ".join(errors):
        add(
            "metrics_unavailable",
            "warning",
            "vLLM /metrics unreachable",
            "The dashboard cannot reach the vLLM Prometheus endpoint; request "
            "counts, latency and rate panels are unavailable.",
            [
                error
                for error in errors
                if error.startswith("vLLM metrics unavailable")
            ][0:1],
        )

    kvwatch_errors = [
        e for e in errors if e.startswith("KVWatch rank")
    ]
    if kvwatch_errors and not kvwatch:
        add(
            "kvwatch_unavailable",
            "warning",
            "All KVWatch endpoints unreachable",
            "No rank-local KVWatch snapshot is available. Cache layout and "
            "per-request detail are unavailable until at least one endpoint "
            "answers.",
            kvwatch_errors[0:1],
        )

    if data.get("snapshot_stale"):
        age = data.get("snapshot_age_seconds")
        age_text = f"{age:.1f}s" if isinstance(age, (int, float)) else "unknown age"
        idle = (
            data.get("source_status", {}).get("vllm_metrics", {}).get("ok")
            and metrics.get("num_requests_running") == 0
            and metrics.get("num_requests_waiting") == 0
            and not kvwatch_errors
        )
        add(
            "snapshot_stale",
            "info" if idle else "warning",
            "vLLM is idle" if idle else "KVWatch snapshot stale",
            (
                "Last available cache layout and configuration are shown. "
                "Per-request details are hidden; KV occupancy uses live vLLM "
                "metrics and physical GPU memory uses live NVML readings."
                if idle else
                "The scheduler snapshot is older than 3 seconds. Per-request "
                "details are hidden; global KV figures use vLLM metrics."
            ),
            [f"Snapshot age: {age_text}"],
        )

    # --- windowed pressure signals --------------------------------------
    perf5 = compute_performance(history_points, now, 300.0)
    perf1 = compute_performance(history_points, now, 60.0)

    running = int(round(metrics.get("num_requests_running", 0.0) or 0))
    waiting = int(round(metrics.get("num_requests_waiting", 0.0) or 0))
    waiting_capacity = int(round(metrics.get("waiting_capacity", 0.0) or 0))
    waiting_deferred = int(round(metrics.get("waiting_deferred", 0.0) or 0))

    # Waiting 60s ago, from history (None when history is short).
    old_point = None
    for point in reversed(history_points):
        if point.get("t", 0.0) <= now - 60:
            old_point = point
            break
    waiting_60s_ago = (
        old_point.get("waiting")
        if old_point is not None
        and isinstance(old_point.get("waiting"), (int, float))
        else None
    )

    if waiting > 0:
        evidence = [
            f"waiting now: {waiting} (capacity {waiting_capacity}, deferred {waiting_deferred})",
        ]
        if waiting_60s_ago is not None:
            evidence.append(f"waiting 60s ago: {waiting_60s_ago}")

        growing = (
            waiting_60s_ago is not None
            and waiting > waiting_60s_ago
        )
        sustained = (
            old_point is not None
            and len([
                p for p in history_points
                if p.get("t", 0.0) > now - 300
                and int(p.get("waiting") or 0) > 0
            ])
            >= max(1, int(300 / 2) // 2)
        )

        if growing or (sustained and waiting_capacity > 0):
            severity = "critical" if sustained else "warning"
            add(
                "queue_growth",
                severity,
                "Request queue growing"
                if growing
                else "Request queue sustained",
                "Requests are waiting to be scheduled. Capacity waits mean the "
                "KV pool or batch cannot admit more; deferred waits mean a "
                "transient constraint (e.g. KV transfer or LoRA budget).",
                evidence,
                tab="diagnostics",
                anchor="dg-requests",
            )

    preemptions = perf5.get("preemptions")
    if isinstance(preemptions, int) and preemptions > 0:
        severity = "critical" if preemptions >= 5 else "warning"
        add(
            "preemptions",
            severity,
            f"{preemptions} preemption(s) in the last 5 min",
            "Preempted requests lose their KV blocks and re-prefill; repeated "
            "preemptions indicate KV pressure or long-running requests hogging "
            "the pool.",
            [f"vllm:num_preemptions delta over 300s: {preemptions}"],
            tab="diagnostics",
            anchor="dg-history",
        )

    failed = perf5.get("failed_requests")
    aborted = perf5.get("aborted_requests")
    if (isinstance(failed, int) and failed > 0) or (
        isinstance(aborted, int) and aborted > 0
    ):
        evidence = []
        if isinstance(failed, int):
            evidence.append(f"finished with error (5 min): {failed}")
        if isinstance(aborted, int):
            evidence.append(f"aborted (5 min): {aborted}")
        add(
            "request_failures",
            "critical" if (isinstance(failed, int) and failed >= 5) else "warning",
            "Request failures or aborts in the last 5 min",
            "vLLM reports requests that finished with error or were aborted. "
            "Inspect the vLLM container logs for the underlying cause.",
            evidence,
            tab="diagnostics",
            anchor="dg-history",
        )

    # Stalled progress: running requests but the output-token counter has not
    # moved for a full minute.
    output_rate_1m = perf1.get("output_tokens_per_sec")
    if running > 0 and output_rate_1m == 0:
        add(
            "stalled_progress",
            "warning",
            "Running requests produce no tokens",
            "Requests are running but vllm:generation_tokens has not increased "
            "for ~60s. May indicate a hung step, a very long prefill, or a "
            "stalled worker.",
            [
                f"running now: {running}",
                "output token counter delta over 60s: 0",
            ],
            tab="diagnostics",
            anchor="dg-requests",
        )

    # KV pressure (from the KV pool, not from physical VRAM).
    per_gpu_scope = kv_scope.get("per_gpu", {})
    usage_percent = per_gpu_scope.get("usage_percent")
    if (
        isinstance(usage_percent, (int, float))
        and usage_percent >= 95.0
        and (running + waiting) > 0
    ):
        add(
            "kv_pressure",
            "warning",
            "KV cache >= 95% occupied while serving",
            "The most-loaded replica's reserved KV pool is nearly full. New "
            "or growing requests may be preempted or queued on capacity.",
            [
                f"KV occupancy (most-loaded replica, per-GPU pool): "
                f"{usage_percent:.1f}%",
                f"running: {running}, waiting: {waiting}",
            ],
            tab="overview",
            anchor="ov-kv",
        )

    # Physical VRAM tight — only with corroborating pressure signals.
    devices = gpu_memory.get("devices", [])
    if devices:
        free_fracs = []
        for device in devices:
            total = _num(device.get("total_gib"))
            free = _num(device.get("free_gib"))
            if total and total > 0 and free is not None:
                free_fracs.append(free / total)
        if free_fracs:
            worst_free = min(free_fracs)
            corroborated = (
                (isinstance(preemptions, int) and preemptions > 0)
                or waiting_capacity > 0
            )
            if worst_free < 0.02 and corroborated:
                add(
                    "physical_vram_tight",
                    "warning",
                    "Physical VRAM nearly exhausted with active pressure",
                    "Free physical VRAM on at least one GPU is below 2% and "
                    "there is concurrent KV pressure or preemption. The "
                    "reserved pools alone explain most of a high-VRAM "
                    "deployment, so this alert is about headroom, not about "
                    "the reservation itself.",
                    [
                        f"lowest free fraction: {worst_free * 100:.1f}%",
                        f"preemptions (5 min): {preemptions if preemptions is not None else 'n/a'}",
                        f"capacity waits: {waiting_capacity}",
                    ],
                    tab="diagnostics",
                    anchor="dg-vram",
                )

    # Per-GPU compute imbalance (informational only).
    utils = [
        _num(device.get("gpu_utilization_percent"))
        for device in devices
    ]
    utils = [u for u in utils if u is not None]
    if running > 0 and len(utils) >= 2 and (max(utils) - min(utils)) >= 30.0:
        add(
            "gpu_imbalance",
            "info",
            "GPU compute utilization is uneven",
            "Visible GPUs differ by >= 30 points in compute utilization while "
            "serving. This can be normal (prefill/decode phases, DP routing) "
            "or a sign of a slow straggler; verify before assuming a problem.",
            [
                f"utilization range: {min(utils):.0f}%..{max(utils):.0f}%",
            ],
            tab="diagnostics",
            anchor="dg-gpu",
        )

    # Speculative decoding effectiveness (informational; acceptance rate alone
    # does not prove or disprove a speedup).
    spec = perf5.get("spec_decode")
    recent_drafts, recent_dt = _counter_delta(
        history_points[-2:], "spec_decode_num_drafts"
    )
    recent_sample = bool(history_points) and (
        now - history_points[-1].get("t", 0) <= max(10.0, HISTORY_INTERVAL_SECONDS * 3)
    )
    if (
        isinstance(spec, dict)
        and running > 0
        and data.get("source_status", {}).get("vllm_metrics", {}).get("ok")
        and recent_sample
        and recent_dt is not None
        and recent_dt <= max(10.0, HISTORY_INTERVAL_SECONDS * 3)
        and recent_drafts is not None
        and recent_drafts > 0
        and spec.get("drafts", 0) >= 100
        and isinstance(spec.get("acceptance_rate"), (int, float))
        and spec["acceptance_rate"] < 0.2
    ):
        add(
            "spec_low_acceptance",
            "info",
            "Speculative draft acceptance is low",
            "Fewer than 20% of draft tokens are accepted over the last 5 "
            "minutes, with drafting active now. Idle seconds do not dilute "
            "this token ratio. A low rate can make speculation a net overhead, but "
            "acceptance alone does not measure speedup — compare end-to-end "
            "latency with and without speculation before acting.",
            [
                f"acceptance rate: {spec['acceptance_rate'] * 100:.1f}%",
                f"drafts (5 min): {spec.get('drafts')}",
            ],
            tab="deep-dive",
            anchor="dd-lifecycle",
        )

    severity_order = {"critical": 0, "warning": 1, "info": 2}
    alerts.sort(key=lambda a: severity_order.get(a["severity"], 9))
    return alerts


# ---------------------------------------------------------------------------
# Combined status
# ---------------------------------------------------------------------------

def build_combined_status() -> dict[str, Any]:
    now = time.time()
    errors: list[str] = []
    source_status: dict[str, Any] = {
        "vllm_metrics": {"ok": False, "error": None},
        "startup": {"ok": False, "error": None},
        "kvwatch": [],
        "nvml": {"ok": False, "error": None},
        "dashboard_uptime_seconds": round(now - HISTORY._started_at, 1),
    }

    # Parse metrics and startup topology first. The startup DP size tells us how
    # many rank-local KVWatch ports should exist.
    try:
        metrics_text = fetch_text(VLLM_METRICS_URL)
        metrics = parse_vllm_metrics(metrics_text)
        source_status["vllm_metrics"]["ok"] = True
    except Exception as exc:
        metrics = {}
        errors.append(
            f"vLLM metrics unavailable: "
            f"{type(exc).__name__}: {exc}"
        )
        source_status["vllm_metrics"]["error"] = str(exc)

    try:
        startup, startup_error = _STARTUP_CACHE.get()
        if startup_error:
            errors.append(startup_error)
            source_status["startup"]["error"] = startup_error
        else:
            source_status["startup"]["ok"] = True
    except Exception as exc:  # pragma: no cover - cache never raises
        startup = {}
        errors.append(
            f"Docker logs unavailable: "
            f"{type(exc).__name__}: {exc}"
        )
        source_status["startup"]["error"] = str(exc)

    kvwatch_snapshots: dict[int, dict[str, Any]] = {}
    kvwatch_urls = kvwatch_urls_for_startup(startup)

    for fallback_rank, url in enumerate(kvwatch_urls):
        try:
            snapshot = fetch_json(url)
            rank = _snapshot_dp_rank(snapshot, fallback_rank)
            snapshot["kvwatch_url"] = url

            age = _snapshot_age_seconds(snapshot)
            source_status["kvwatch"].append(
                {
                    "rank": rank,
                    "url": url,
                    "ok": True,
                    "error": None,
                    "age_seconds": (
                        round(age, 2) if age is not None else None
                    ),
                    "stale": age is not None and age > 3.0,
                }
            )

            if metrics and age is not None and age > 3.0:
                engine_metrics = (
                    metrics.get("engines", {}).get(str(rank), {})
                    if isinstance(metrics.get("engines"), dict)
                    else {}
                )
                if not engine_metrics and len(kvwatch_urls) == 1:
                    engine_metrics = metrics
                if engine_metrics:
                    snapshot = reconcile_stale_kvwatch(
                        snapshot,
                        engine_metrics,
                        age,
                        stale_after_seconds=3.0,
                    )
                    snapshot["kvwatch_url"] = url

            kvwatch_snapshots[rank] = snapshot
        except Exception as exc:
            source_status["kvwatch"].append(
                {
                    "rank": fallback_rank,
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "age_seconds": None,
                    "stale": None,
                }
            )
            errors.append(
                f"KVWatch rank {fallback_rank} unavailable at {url}: "
                f"{type(exc).__name__}: {exc}"
            )

    kvwatch = merge_kvwatch_snapshots(
        kvwatch_snapshots,
        startup,
        metrics,
    )

    try:
        gpu_memory = get_gpu_memory_status()
        source_status["nvml"]["ok"] = True
    except Exception as exc:
        gpu_memory = {}
        source_status["nvml"]["error"] = f"{type(exc).__name__}: {exc}"
        errors.append(
            f"NVML unavailable: {type(exc).__name__}: {exc}"
        )

    snapshot_ages = [
        age
        for snapshot in kvwatch_snapshots.values()
        if (age := _snapshot_age_seconds(snapshot)) is not None
    ]
    snapshot_age_seconds = max(snapshot_ages) if snapshot_ages else None
    snapshot_stale = any(age > 3.0 for age in snapshot_ages)

    vram_breakdown = build_vram_breakdown(
        startup,
        kvwatch,
        gpu_memory,
    )

    dp_replicas = build_dp_replica_status(
        startup,
        kvwatch,
        metrics,
        gpu_memory,
        vram_breakdown,
    )

    kv_scope = compute_kv_scopes(
        startup,
        kvwatch,
        metrics,
        dp_replicas,
        vram_breakdown,
    )

    data: dict[str, Any] = {
        "generated_at_unix": now,
        "snapshot_age_seconds": snapshot_age_seconds,
        "snapshot_stale": snapshot_stale,
        "startup": startup,
        "metrics": metrics,
        "gpu_memory": gpu_memory,
        "vram_breakdown": vram_breakdown,
        "dp_replicas": dp_replicas,
        "kvwatch_urls": kvwatch_urls,
        "kvwatch": kvwatch,
        "errors": errors,
        "kv_scope": kv_scope,
        "source_status": source_status,
        "waiting_requests": [
            {"dp_rank": rank, **record}
            for rank, record in collect_waiting_requests(kvwatch)
        ],
        "waiting_view_available": waiting_view_available(kvwatch),
        "lifecycle_available": lifecycle_available(kvwatch),
    }

    # Server-side history sample (time-gated; multiple pollers do not
    # multiply samples).
    HISTORY.sample(now, build_history_point(now, data))

    points = HISTORY.points()
    data["history"] = HISTORY.info()
    # Use the same adjacent-sample counter rates as the Diagnostics charts.
    latest = points[-2:]
    current: dict[str, Any] = {"elapsed_seconds": None, "sample_age_seconds": None}
    if latest:
        current["sample_age_seconds"] = max(0.0, now - latest[-1]["t"])
    for key, counter in (("output_tokens_per_sec", "generation_tokens"),
                         ("input_tokens_per_sec", "prompt_tokens")):
        delta, dt = _counter_delta(latest, counter)
        fresh = (
            current["sample_age_seconds"] is not None
            and current["sample_age_seconds"] <= max(10.0, HISTORY_INTERVAL_SECONDS * 3)
            and dt is not None
            and dt <= max(10.0, HISTORY_INTERVAL_SECONDS * 3)
            and source_status.get("vllm_metrics", {}).get("ok")
        )
        current[key] = delta / dt if fresh and delta is not None else None
        if fresh:
            current["elapsed_seconds"] = dt
    data["current_throughput"] = current
    # Retain the most recent nonzero sampled input rate, not a prefill-speed estimate.
    data["last_input_burst"] = None
    for index in range(len(points) - 1, 0, -1):
        pair = points[index - 1:index + 1]
        delta, dt = _counter_delta(pair, "prompt_tokens")
        if delta is not None and delta > 0 and dt is not None and dt <= max(10.0, HISTORY_INTERVAL_SECONDS * 3):
            data["last_input_burst"] = {
                "tokens_per_sec": delta / dt,
                "observed_at": pair[-1]["t"],
                "interval_seconds": dt,
            }
            break
    # Latest interval containing first-token observations, including while idle.
    data["latest_ttft"] = None
    for index in range(len(points) - 1, 0, -1):
        pair = points[index - 1:index + 1]
        stats = _latency_stats(pair, "time_to_first_token_seconds")
        if stats and stats.get("p95") is not None:
            data["latest_ttft"] = {
                "p95": stats["p95"],
                "observed_at": pair[-1]["t"],
                "interval_seconds": pair[-1]["t"] - pair[0]["t"],
            }
            break
    data["performance"] = {
        str(window): compute_performance(points, now, float(window))
        for window in (60, 300, 900, 3600)
    }
    data["active_performance"] = {
        str(window): compute_performance(points, now, float(window), active_only=True)
        for window in (60, 300, 900, 3600)
    }
    data["alerts"] = compute_alerts(data, points, now)

    return data


def build_history_response(
    window_seconds: float,
    points: list[dict[str, Any]],
    now: float,
) -> dict[str, Any]:
    """Downsampled series for the time-series charts."""

    window_seconds = max(30.0, min(float(window_seconds), 3600.0))
    cutoff = now - window_seconds
    in_window = [p for p in points if p.get("t", 0.0) >= cutoff]

    # One anchor point just before the window so windowed rates at the left
    # edge are still defined.
    anchor = None
    for point in reversed(points):
        if point.get("t", 0.0) < cutoff:
            anchor = point
            break

    target_points = max(60, min(240, int(window_seconds / 5)))
    if len(in_window) > target_points:
        step = len(in_window) / target_points
        in_window = [
            in_window[int(i * step)]
            for i in range(target_points)
        ]

    series: dict[str, Any] = {
        "running": [],
        "waiting": [],
        "waiting_capacity": [],
        "kv_usage_percent": [],
        "output_tokens_per_sec": [],
        "input_tokens_per_sec": [],
        "completions_per_sec": [],
        "ttft_p50": [],
        "ttft_p95": [],
        "itl_p50": [],
        "itl_p95": [],
        "queue_time_p50": [],
        "queue_time_p95": [],
        "preemptions_per_min": [],
        "prefix_hit_rate": [],
        "gpu_util": {},
        "vram_used_gib": {},
    }

    if anchor is not None:
        in_window = [anchor, *in_window]

    gpu_util: dict[str, list] = {}
    vram_used: dict[str, list] = {}

    for index, point in enumerate(in_window):
        t = point.get("t")
        if t is None:
            continue
        series["running"].append([t, point.get("running")])
        series["waiting"].append([t, point.get("waiting")])
        series["waiting_capacity"].append([t, point.get("waiting_capacity")])
        series["kv_usage_percent"].append([t, point.get("kv_usage_percent")])

        if index > 0:
            prev = in_window[index - 1]
            prev_t = prev.get("t")
            dt = float(t) - float(prev_t)
            if dt > 0:
                def counter_rate(name: str) -> Any:
                    a = (prev.get("counters") or {}).get(name)
                    b = (point.get("counters") or {}).get(name)
                    if a is None or b is None or (b - a) < 0:
                        return None
                    return round((b - a) / dt, 3)

                series["output_tokens_per_sec"].append(
                    [t, counter_rate("generation_tokens")]
                )
                series["input_tokens_per_sec"].append(
                    [t, counter_rate("prompt_tokens")]
                )
                sa = prev.get("request_success") or {}
                sb = point.get("request_success") or {}
                ta = sum(sa.values())
                tb = sum(sb.values())
                if tb >= ta:
                    series["completions_per_sec"].append(
                        [t, round((tb - ta) / dt, 4)]
                    )
                else:
                    series["completions_per_sec"].append([t, None])
                pa = (prev.get("counters") or {}).get("num_preemptions")
                pb = (point.get("counters") or {}).get("num_preemptions")
                if pa is not None and pb is not None and (pb - pa) >= 0:
                    series["preemptions_per_min"].append(
                        [t, round((pb - pa) / dt * 60.0, 2)]
                    )
                else:
                    series["preemptions_per_min"].append([t, None])

                for hist_name, p50_key, p95_key in (
                    ("time_to_first_token_seconds", "ttft_p50", "ttft_p95"),
                    ("inter_token_latency_seconds", "itl_p50", "itl_p95"),
                    ("request_queue_time_seconds", "queue_time_p50", "queue_time_p95"),
                ):
                    stats = _latency_stats([prev, point], hist_name)
                    if stats is not None:
                        series[p50_key].append([t, stats.get("p50")])
                        series[p95_key].append([t, stats.get("p95")])
                    else:
                        series[p50_key].append([t, None])
                        series[p95_key].append([t, None])

                qa = (prev.get("counters") or {}).get("prefix_cache_queries")
                qb = (point.get("counters") or {}).get("prefix_cache_queries")
                ha = (prev.get("counters") or {}).get("prefix_cache_hits")
                hb = (point.get("counters") or {}).get("prefix_cache_hits")
                if (
                    qa is not None and qb is not None
                    and ha is not None and hb is not None
                    and (qb - qa) >= 0 and (hb - ha) >= 0
                ):
                    dq = qb - qa
                    series["prefix_hit_rate"].append(
                        [t, round((hb - ha) / dq, 4) if dq > 0 else None]
                    )
                else:
                    series["prefix_hit_rate"].append([t, None])

        for gpu in point.get("gpus", []):
            key = str(gpu.get("i"))
            gpu_util.setdefault(key, []).append([t, gpu.get("u")])
            vram_used.setdefault(key, []).append([t, gpu.get("v")])

    series["gpu_util"] = gpu_util
    series["vram_used_gib"] = vram_used

    # Windowed token-length distributions for the histogram charts.
    window_points = _points_for_window(points, now, window_seconds)
    prompt_dist = _distribution(window_points, "request_prompt_tokens")
    generation_dist = _distribution(window_points, "request_generation_tokens")

    return {
        "window_seconds": window_seconds,
        "generated_at_unix": now,
        "samples": len(in_window),
        "series": series,
        "distributions": {
            "prompt_tokens": prompt_dist,
            "generation_tokens": generation_dist,
        },
        "history": HISTORY.info(),
    }


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        # The dashboard must never go silent: any handler failure becomes an
        # explicit 500 JSON response plus a full traceback in the container
        # log, instead of a dropped connection ("Empty reply from server").
        try:
            self._route()
        except Exception:
            traceback.print_exc()
            try:
                body = json.dumps({
                    "status": "error",
                    "error": (
                        "dashboard request failed; full traceback is in "
                        "the container log (docker logs <container>)"
                    ),
                }).encode("utf-8")
                self._send(500, body, "application/json; charset=utf-8")
            except Exception:
                traceback.print_exc()

    def _route(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path in {"/", "/index.html"}:
            body = PAGE_TEMPLATE.encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
            return

        if path == "/health":
            # Liveness probe: must work even when every upstream source is
            # broken, so it never touches the status builder.
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
            return

        data = build_combined_status()

        if path == "/api/status":
            body = json.dumps(data, indent=2, default=str).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
        elif path == "/api/history":
            params = urllib.parse.parse_qs(parsed.query)
            try:
                window = float((params.get("window") or ["300"])[0])
            except (TypeError, ValueError):
                window = 300.0
            body = json.dumps(
                build_history_response(
                    window,
                    HISTORY.points(),
                    data.get("generated_at_unix", time.time()),
                ),
                default=str,
            ).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
        else:
            self.send_error(404)
            return

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(
        self,
        _format: str,
        *_args: object,
    ) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(
        (HOST, PORT),
        DashboardHandler,
    )

    print(
        f"KVWatch dashboard listening on "
        f"http://{HOST}:{PORT}",
        flush=True,
    )

    server.serve_forever()




# ---------------------------------------------------------------------------
# Frontend: single-page dashboard with Overview / Diagnostics / Deep Dive
# ---------------------------------------------------------------------------
#
# The page is data-free; the browser polls /api/status every 2s and
# /api/history every 10s. Tab, sort, scope, selection and window state live
# in the page, so refreshes never reset them. All values are rendered from
# the API response; nothing is invented server-side or client-side.

PAGE_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>vLLM KVWatch</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #101218;
    --panel: #191d27;
    --panel2: #141821;
    --line: #2a3040;
    --line2: #353c4d;
    --text: #eef1f6;
    --muted: #9ea7b8;
    --dim: #9aa5b8;
    --accent: #67b7ff;
    --ok: #4cc38a;
    --ok-bg: #123526;
    --warn: #f4c95d;
    --warn-bg: #3a3012;
    --crit: #ff7b72;
    --crit-bg: #401b20;
    --info: #8ea2c0;
    --kv-active: #67b7ff;
    --kv-unused: #275977;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-family: Inter, system-ui, "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  html { scrollbar-color: #3a4152 #141821; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-size: 14px;
    line-height: 1.45;
  }
  main { max-width: 1560px; margin: 0 auto; padding: 14px 20px 60px; }

  /* ---------- header ---------- */
  .topbar {
    display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center;
    padding: 12px 16px; margin-bottom: 10px;
    background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
  }
  .brand { font-size: 1.1rem; font-weight: 750; letter-spacing: .01em; }
  .brand small { color: var(--muted); font-weight: 500; }
  .model-line { color: var(--muted); font-size: .85rem; display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; }
  .model-line strong { color: var(--text); font-weight: 650; }
  .header-right { margin-left: auto; display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; }
  .conn { display: flex; gap: 6px; flex-wrap: wrap; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600;
    border: 1px solid var(--line2); background: var(--panel2); color: var(--muted);
    white-space: nowrap;
  }
  .pill .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; flex: 0 0 auto; }
  .pill.ok { color: var(--ok); border-color: #2c5a41; background: var(--ok-bg); }
  .pill.warn { color: var(--warn); border-color: #5a4a1c; background: var(--warn-bg); }
  .pill.crit { color: var(--crit); border-color: #6e3138; background: var(--crit-bg); }
  select, button.pill-btn {
    background: var(--panel2); color: var(--text); border: 1px solid var(--line2);
    border-radius: 8px; padding: 4px 8px; font-size: .8rem; font-family: inherit;
  }
  button.pill-btn:hover { border-color: var(--accent); }
  .window-pills { display: inline-flex; gap: 4px; }
  .window-pills button {
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 999px; padding: 3px 10px; font-size: .78rem; cursor: pointer; font-family: inherit;
  }
  .window-pills button.active { background: var(--panel2); border-color: var(--line2); color: var(--text); font-weight: 650; }
  details.config {
    width: 100%; margin-top: 6px; font-size: .8rem; color: var(--muted);
  }
  details.config summary { cursor: pointer; color: var(--accent); user-select: none; }
  .config-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    gap: 4px 18px; margin-top: 8px; font-family: var(--mono); font-size: .74rem;
  }
  .config-grid div span { color: var(--dim); }

  /* ---------- tabs ---------- */
  .tabs {
    display: flex; gap: 6px; align-items: center; margin: 6px 0 14px;
    border-bottom: 1px solid var(--line); padding-bottom: 0;
  }
  .tabs button {
    background: none; border: none; color: var(--muted); font-size: .95rem;
    padding: 8px 14px; cursor: pointer; border-bottom: 2px solid transparent;
    font-family: inherit; font-weight: 600;
  }
  .tabs button.active { color: var(--text); border-bottom-color: var(--accent); }
  .tabs .alert-badges { margin-left: auto; display: flex; gap: 6px; }
  .badge {
    font-size: .72rem; font-weight: 700; padding: 2px 8px; border-radius: 999px;
  }
  .badge.crit { background: var(--crit-bg); color: var(--crit); border: 1px solid #6e3138; }
  .badge.warn { background: var(--warn-bg); color: var(--warn); border: 1px solid #5a4a1c; }

  /* ---------- panels ---------- */
  .panel {
    background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
    padding: 14px 16px; margin-bottom: 14px; min-width: 0;
  }
  .panel > h2 {
    margin: 0 0 10px; font-size: .95rem; font-weight: 700; letter-spacing: .02em;
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .panel > h2 .sub { color: var(--dim); font-weight: 500; font-size: .76rem; }
  .grid-3 { display: grid; grid-template-columns: 1.15fr 1fr 0.95fr; gap: 14px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .grid-2-wide { display: grid; grid-template-columns: 1.4fr 1fr; gap: 14px; }
  .overview-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; align-items: start; }
  .headline-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin: 14px 0; }
  .headline { padding: 14px; border: 1px solid var(--line); background: var(--panel2); border-radius: 10px; }
  .headline .k { color: var(--muted); font-size: .8rem; }
  .headline .v { display: block; margin-top: 5px; font-size: 1.65rem; font-weight: 750; font-variant-numeric: tabular-nums; }
  .headline .hint { color: var(--dim); font-size: .75rem; }
  .input-burst { border-top: 1px solid var(--line); margin-top: 12px; padding-top: 10px; }
  .input-burst .burst-value { display: block; margin: 3px 0; font-size: 1.2rem; font-variant-numeric: tabular-nums; }
  .input-burst .hint { display: block; }
  .input-burst .burst-caption { margin-top: 5px; }
  .spec-positions { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--line); }
  .spec-position-bars { display: flex; gap: 8px; margin-top: 10px; overflow-x: auto; }
  .spec-position { flex: 1; min-width: 44px; text-align: center; font-size: .72rem; color: var(--muted); }
  .spec-position-track { height: 44px; background: var(--panel2); border-radius: 4px; display: flex; align-items: flex-end; overflow: hidden; margin: 5px 0; }
  .spec-position-fill { width: 100%; background: #8b7cf6; }
  .chart-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-top: 14px; }
  .chart-card { min-width: 0; padding: 14px; background: var(--panel2); border: 1px solid var(--line); border-radius: 10px; }
  .fold { margin-top: 14px; border-top: 1px solid var(--line); padding-top: 12px; }
  .fold > summary { cursor: pointer; color: var(--muted); font-size: .85rem; font-weight: 650; }
  .fold > summary:hover { color: var(--text); }
  .fold[open] > summary { margin-bottom: 12px; }
  .alert-strip { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 18px; padding: 10px 16px; }
  .alert-strip strong { color: var(--ok); font-size: .85rem; }
  .alert-strip span { color: var(--muted); font-size: .78rem; }
  .idle-notice { padding: 10px 16px; color: var(--muted); font-size: .82rem; }
  .idle-notice .title { font-weight: 600; }
  .idle-notice .fold { border: 0; margin-top: 5px; padding-top: 0; }
  .idle-notice .fold > summary { font-size: .76rem; font-weight: 500; }
  .throughput-controls { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; color: var(--muted); font-size: .8rem; }
  .gpu-memory-device + .gpu-memory-device { border-top: 1px solid var(--line); padding-top: 12px; margin-top: 14px; }
  .gpu-memory-heading { display: flex; align-items: baseline; flex-wrap: wrap; gap: 8px; font-size: .8rem; }
  .gpu-memory-heading span { color: var(--muted); }
  .gpu-memory-values { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin-top: 10px; }
  .gpu-memory-values strong { display: block; font-size: 1.45rem; font-variant-numeric: tabular-nums; }
  .gpu-memory-values small { color: var(--muted); font-size: .75rem; }
  .gpu-memory-device .segbar { height: 8px; margin: 10px 0; }
  .allocation-preview { border-top: 1px solid var(--line); margin-top: 16px; padding-top: 14px; }
  .allocation-preview h3 { font-size: .85rem; margin: 0; }
  .allocation-preview .segbar { height: 16px; }
  .allocation-legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: .73rem; color: var(--muted); }
  .allocation-link { margin-top: 12px; cursor: pointer; }
  #ov-requests .v.big { font-size: 2rem; }
  #ov-perf .stat { justify-content: space-between; gap: 16px; padding: 3px 0; }
  #ov-perf .stat .v { text-align: right; }
  .performance-section h3 { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; margin: 14px 0 8px; font-size: .9rem; }
  .performance-section h3 .window-pills { margin-left: auto; }
  .performance-section.time-series { border-top: 1px solid var(--line); margin-top: 18px; padding-top: 2px; }
  .active-only-control { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; margin: 10px 0 14px; font-size: .8rem; cursor: pointer; }
  .active-only-control input { accent-color: var(--accent); }
  .active-only-control .hint { color: var(--muted); font-size: .74rem; }
  .chart svg text { fill: var(--muted); }
  a.pill-btn { display: inline-block; color: var(--accent); border: 1px solid var(--line2); border-radius: 8px; padding: 8px 12px; text-decoration: none; }
  @media (max-width: 860px) { .overview-grid, .chart-grid { grid-template-columns: 1fr; } }
  @media (max-width: 480px) { .headline-grid { grid-template-columns: 1fr; } main { padding: 12px 12px 40px; } }
  @media (max-width: 1250px) { .grid-3 { grid-template-columns: 1fr 1fr; } }
  @media (max-width: 860px) { .grid-3, .grid-2, .grid-2-wide { grid-template-columns: 1fr; } }

  .stat { display: flex; align-items: baseline; gap: 8px; margin: 4px 0; }
  .stat .k { color: var(--muted); font-size: .82rem; min-width: 148px; }
  .stat .v { font-weight: 650; font-variant-numeric: tabular-nums; }
  .stat .v.big { font-size: 1.5rem; }
  .stat .hint { color: var(--dim); font-size: .74rem; }
  .chip {
    display: inline-block; padding: 1px 8px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--line2);
    font-size: .74rem; color: var(--muted); margin: 1px 3px 1px 0;
  }
  .chip.hl { color: var(--warn); border-color: #5a4a1c; }

  /* status band */
  .status-band { display: flex; flex-wrap: wrap; gap: 10px 22px; align-items: center; }
  .status-item { display: flex; flex-direction: column; gap: 2px; }
  .status-item .k { color: var(--dim); font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; }
  .status-item .v { font-weight: 700; font-size: .95rem; }
  .status-item .v small { color: var(--muted); font-weight: 500; }
  .status-item .v.ok { color: var(--ok); }
  .status-item .v.warn { color: var(--warn); }
  .status-item .v.crit { color: var(--crit); }

  /* bars */
  .segbar { display: flex; height: 22px; border-radius: 999px; overflow: hidden; border: 1px solid var(--line2); background: var(--panel2); margin: 8px 0; }
  .segbar .seg { height: 100%; min-width: 1px; }
  .segbar .legend-row { display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 8px; font-size: .78rem; color: var(--muted); }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }

  /* tables */
  .tbl-wrap { overflow-x: auto; }
  table.tbl { width: 100%; border-collapse: collapse; font-size: .82rem; }
  table.tbl th, table.tbl td {
    padding: 7px 10px; border-bottom: 1px solid var(--line); text-align: left;
    white-space: nowrap; font-variant-numeric: tabular-nums;
  }
  table.tbl th {
    color: var(--muted); font-size: .74rem; font-weight: 650; cursor: default;
    position: sticky; top: 0; background: var(--panel);
  }
  table.tbl th.sortable { cursor: pointer; user-select: none; }
  table.tbl th.sortable:hover { color: var(--text); }
  table.tbl td.num, table.tbl th.num { text-align: right; }
  table.tbl tr.clickable { cursor: pointer; }
  table.tbl tr.clickable:hover { background: var(--panel2); }
  table.tbl tr.selected { background: #1b2436; outline: 1px solid var(--line2); }
  .empty-row { color: var(--muted); text-align: center; padding: 18px; }
  code.mono { font-family: var(--mono); font-size: .78rem; word-break: break-all; }

  .note { color: var(--muted); font-size: .78rem; margin-top: 8px; }
  .note.warn { color: var(--warn); }
  .note.crit { color: var(--crit); }
  .note.ok { color: var(--ok); }
  .unavailable {
    color: var(--dim); background: var(--panel2); border: 1px dashed var(--line2);
    border-radius: 8px; padding: 10px 12px; font-size: .8rem;
  }
  .kind {
    font-size: .68rem; font-weight: 700; padding: 1px 7px; border-radius: 999px;
    letter-spacing: .04em;
  }
  .kind.measured { background: var(--ok-bg); color: var(--ok); border: 1px solid #2c5a41; }
  .kind.estimated { background: var(--warn-bg); color: var(--warn); border: 1px solid #5a4a1c; }
  .kind.derived { background: #1b2436; color: var(--accent); border: 1px solid var(--line2); }

  /* alerts */
  .alert {
    display: flex; gap: 10px; padding: 9px 10px; border-radius: 9px; margin-bottom: 8px;
    border: 1px solid var(--line); background: var(--panel2);
  }
  .alert .icon { flex: 0 0 auto; font-weight: 800; font-size: .85rem; padding-top: 1px; }
  .alert.critical { border-color: #6e3138; background: var(--crit-bg); }
  .alert.critical .icon { color: var(--crit); }
  .alert.warning { border-color: #5a4a1c; background: var(--warn-bg); }
  .alert.warning .icon { color: var(--warn); }
  .alert.info { border-color: var(--line2); }
  .alert.info .icon { color: var(--info); }
  .alert .title { font-weight: 700; font-size: .85rem; }
  .alert .detail { color: var(--muted); font-size: .78rem; margin-top: 2px; }
  .alert .evidence { margin-top: 5px; font-family: var(--mono); font-size: .72rem; color: var(--dim); }
  .alert a { color: var(--accent); font-size: .76rem; text-decoration: none; cursor: pointer; }
  .alert a:hover { text-decoration: underline; }

  /* charts */
  .chart { width: 100%; }
  .chart svg { display: block; }
  .chart .legend { display: flex; flex-wrap: wrap; gap: 4px 14px; margin-top: 6px; font-size: .76rem; color: var(--muted); }
  .chart .legend b { color: var(--text); font-weight: 650; }

  /* drawer */
  .drawer-backdrop {
    position: fixed; inset: 0; background: rgba(5, 8, 12, .55); z-index: 40;
  }
  .drawer {
    position: fixed; top: 0; right: 0; bottom: 0; width: min(560px, 94vw);
    background: var(--panel); border-left: 1px solid var(--line2); z-index: 41;
    overflow-y: auto; padding: 18px 20px 40px;
  }
  .drawer h3 { margin: 0 0 4px; font-size: 1.05rem; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .drawer .close {
    margin-left: auto; background: none; border: 1px solid var(--line2); color: var(--muted);
    border-radius: 8px; padding: 3px 10px; cursor: pointer; font-family: inherit;
  }
  .drawer .close:hover { color: var(--text); }
  .drawer section { margin-top: 16px; }
  .drawer h4 { margin: 0 0 8px; font-size: .8rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }

  .copy-btn {
    background: none; border: 1px solid var(--line2); color: var(--muted);
    border-radius: 6px; padding: 1px 7px; cursor: pointer; font-size: .7rem; font-family: inherit;
  }
  .copy-btn:hover { color: var(--text); border-color: var(--accent); }
  .id-short { font-family: var(--mono); font-size: .8rem; }

  .disconnected-banner {
    background: var(--crit-bg); border: 1px solid #6e3138; color: var(--crit);
    border-radius: 10px; padding: 10px 14px; margin-bottom: 12px; font-weight: 600;
  }
  .section-help { color: var(--dim); font-size: .78rem; margin: 4px 0 0; }
  a.plain { color: var(--accent); text-decoration: none; }
  a.plain:hover { text-decoration: underline; }
  .kv-scope-pills { margin-left: auto; display: inline-flex; gap: 3px; }
  .kv-scope-pills button {
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 999px; padding: 2px 9px; font-size: .74rem; cursor: pointer; font-family: inherit;
  }
  .kv-scope-pills button.active { background: var(--panel2); border-color: var(--line2); color: var(--text); font-weight: 650; }
  .gpu-row { display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: baseline; padding: 6px 2px; border-bottom: 1px solid var(--line); font-size: .82rem; }
  .gpu-row:last-child { border-bottom: none; }
  .gpu-row .idx { font-weight: 700; min-width: 48px; }
  .gpu-row .name { color: var(--dim); font-size: .74rem; }
  .view-toggle { display: inline-flex; gap: 4px; margin-left: auto; }
  .view-toggle button {
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 999px; padding: 2px 10px; font-size: .76rem; cursor: pointer; font-family: inherit;
  }
  .view-toggle button.active { background: var(--panel2); border-color: var(--line2); color: var(--text); font-weight: 650; }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">KVWatch <small>vLLM</small></div>
  <div class="model-line" id="model-line">Loading…</div>
  <div class="header-right">
    <span id="scope-select-wrap" style="display:none">
      <label for="scope-select" style="color:var(--dim);font-size:.78rem">Scope</label>
      <select id="scope-select"></select>
    </span>
    <div class="conn" id="conn-pills"></div>
    <div class="pill" id="last-update" title="Time since the dashboard last collected a full status">—</div>
  </div>
  <details class="config">
    <summary>Configuration &amp; telemetry sources</summary>
    <div class="config-grid" id="config-grid"></div>
    <div class="note" id="endpoint-note"></div>
  </details>
</header>

<div class="tabs" role="tablist">
  <button data-tab="overview" class="active" role="tab">Overview</button>
  <button data-tab="diagnostics" role="tab">Diagnostics</button>
  <button data-tab="deep-dive" role="tab">Deep Dive</button>
  <span class="alert-badges" id="alert-badges"></span>
</div>

<main>
  <div id="disconnected-banner" class="disconnected-banner" hidden></div>
  <section id="tab-overview"></section>
  <section id="tab-diagnostics" hidden></section>
  <section id="tab-deep-dive" hidden></section>
</main>

<div id="drawer-backdrop" class="drawer-backdrop" hidden></div>
<aside id="drawer" class="drawer" hidden></aside>

<noscript><p style="padding:20px;color:#ff7b72">The dashboard requires JavaScript (it polls /api/status; no server-side rendering of data is available).</p></noscript>

<script>
"use strict";

/* ============================== state ==================================== */
const S = {
  tab: "overview",
  kvScope: "per_gpu",      // per_gpu | tp_group | worker
  perfWindow: 300,         // seconds
  activeOnly: false,
  histWindow: 300,         // seconds
  reqView: "active",       // active | waiting
  sort: { key: "context", dir: -1 },
  waitingSort: { key: "elapsed", dir: -1 },
  selected: null,          // selected request id (persists across refreshes)
  scope: "all",            // "all" | DP replica rank
  disconnectedSince: null,
};
let DATA = null;
let HIST = null;
const expandedSections = new Set();
function disclosure(key, label, ...children) {
  const node = el("details", { class: "fold", open: expandedSections.has(key) },
    el("summary", { text: label }), ...children);
  node.addEventListener("toggle", () => {
    if (!node.isConnected) return;
    if (node.open) expandedSections.add(key); else expandedSections.delete(key);
    if (node.open) node.querySelectorAll(".chart").forEach(chart => { if (chart.redraw) chart.redraw(); });
  });
  return node;
}

/* ============================ formatting ================================= */
const fmt = {
  num: v => v == null ? "—" : Math.round(v).toLocaleString("en-US"),
  gib: v => v == null ? "—" :
    (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)) + " GiB",
  sec: v => v == null ? "—" :
    (v < 1 ? Math.round(v * 1000) + " ms" : v < 120 ? v.toFixed(1) + " s" : (v / 60).toFixed(1) + " min"),
  ms: v => v == null ? "—" : Math.round(v * 1000) + " ms",
  pct: v => v == null ? "—" : v.toFixed(1) + "%",
  pct1: v => v == null ? "—" : (v * 100).toFixed(1) + "%",
  rate: v => v == null ? "—" : (v >= 100 ? v.toFixed(0) : v.toFixed(1)) + " /s",
  tok: v => v == null ? "—" : Math.round(v).toLocaleString("en-US") + " tok/s",
  tok1: v => v == null ? "—" : (v >= 100 ? v.toFixed(0) : v.toFixed(1)) + " tok/s",
  time: t => t == null ? "—" : new Date(t * 1000).toLocaleTimeString([], { hour12: false }),
  age: s => s == null ? "—" :
    (s < 1 ? Math.round(s * 1000) + " ms" : s < 90 ? s.toFixed(1) + " s" : Math.round(s / 60) + " min"),
  k: v => v == null ? "—" :
    (v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : v >= 1e3 ? (v / 1e3).toFixed(v >= 1e5 ? 0 : 1) + "K" : String(Math.round(v))),
};

/* ============================== DOM utils =============================== */
function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k === "html") node.innerHTML = v;
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v);
    }
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

function copyText(text, btn) {
  const done = () => {
    if (!btn) return;
    const old = btn.textContent;
    btn.textContent = "copied";
    setTimeout(() => { btn.textContent = old; }, 900);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(done);
  } else {
    const ta = el("textarea", { style: "position:fixed;opacity:0" }, text);
    document.body.append(ta); ta.select();
    try { document.execCommand("copy"); } catch (e) { /* ignore */ }
    ta.remove(); done();
  }
}

/* ============================ data helpers ============================== */
function dpSize() {
  const par = (DATA && DATA.kvwatch && DATA.kvwatch.parallelism) || {};
  return Number(par.data_parallel_size) || Number((DATA && DATA.startup || {}).data_parallel_size) || 1;
}
function tpSize() {
  const par = (DATA && DATA.kvwatch && DATA.kvwatch.parallelism) || {};
  return Number(par.tensor_parallel_size) || Number((DATA && DATA.startup || {}).tensor_parallel_size) || 1;
}
function ppSize() {
  const par = (DATA && DATA.kvwatch && DATA.kvwatch.parallelism) || {};
  return Number(par.pipeline_parallel_size) || Number((DATA && DATA.startup || {}).pipeline_parallel_size) || 1;
}
function dcpSize() {
  return Number((DATA && DATA.startup || {}).decode_context_parallel_size) || 1;
}
function replica() {
  if (S.scope === "all" || dpSize() <= 1) return null;
  return ((DATA && DATA.dp_replicas) || []).find(r => r.rank === Number(S.scope)) || null;
}
function scopedGpus() {
  const g = (DATA && DATA.gpu_memory && DATA.gpu_memory.devices) || [];
  const rep = replica();
  return rep ? (rep.gpus || []) : g;
}
function scopedRequests() {
  if (!DATA || !DATA.kvwatch) return [];
  const kv = DATA.kvwatch;
  const out = [];
  const push = (rank, req) => {
    if (S.scope === "all" || rank == null || rank === Number(S.scope)) out.push({ rank: rank == null ? null : rank, id: req.request_id || req._id, req });
  };
  if (kv.replicas && typeof kv.replicas === "object") {
    for (const [rank, snap] of Object.entries(kv.replicas)) {
      if (!snap || !snap.requests) continue;
      for (const [id, req] of Object.entries(snap.requests)) push(Number(rank), { ...req, _id: id });
    }
  } else if (kv.requests) {
    for (const [id, req] of Object.entries(kv.requests)) push(req.dp_rank != null ? Number(req.dp_rank) : null, { ...req, _id: id });
  }
  return out;
}
function scopedWaiting() {
  if (!DATA) return [];
  return (DATA.waiting_requests || []).filter(r =>
    S.scope === "all" || r.dp_rank == null || r.dp_rank === Number(S.scope));
}
function scopedKV() {
  const rep = replica();
  const scope = S.kvScope;
  if (!rep) return DATA.kv_scope ? DATA.kv_scope[scope] : {};
  const usage = Math.max(0, Math.min((rep.kv_cache_usage_percent || 0) / 100, 1));
  const reservedPerGpu = rep.kv_reserved_gib_avg || 0;
  const gpus = rep.gpus_per_replica || tpSize() * ppSize();
  const base = {
    per_gpu: {
      used_gib: reservedPerGpu * usage, total_gib: reservedPerGpu,
      free_gib: Math.max(0, reservedPerGpu * (1 - usage)),
      usage_percent: usage * 100,
      scope_label: `DP rank ${rep.rank} · per-GPU pool`, source: "vllm-metrics (per-engine)",
    },
    tp_group: {
      used_gib: reservedPerGpu * gpus * usage, total_gib: reservedPerGpu * gpus,
      free_gib: Math.max(0, reservedPerGpu * gpus * (1 - usage)),
      usage_percent: usage * 100,
      scope_label: `DP rank ${rep.rank} · across TP=${gpus}`, source: "vllm-metrics (per-engine)",
    },
    worker: {
      used_gib: reservedPerGpu * gpus * usage, total_gib: reservedPerGpu * gpus,
      free_gib: Math.max(0, reservedPerGpu * gpus * (1 - usage)),
      usage_percent: usage * 100,
      scope_label: `DP rank ${rep.rank} replica total (${gpus} GPUs)`, source: "vllm-metrics (per-engine)",
    },
  };
  return base[scope] || {};
}
function contextLimit() { return (DATA && DATA.startup || {}).max_model_len || null; }
function now() { return DATA ? DATA.generated_at_unix : Date.now() / 1000; }
function perfFor(windowSec) { return DATA && DATA.performance ? DATA.performance[String(windowSec)] : null; }
function idleSnapshot() {
  return !!(DATA && (DATA.alerts || []).some(a => a.id === "snapshot_stale" && a.severity === "info"));
}
function hasLifecycle() { return !!(DATA && DATA.lifecycle_available); }
function hasWaitingView() { return !!(DATA && DATA.waiting_view_available); }

function shortId(id) {
  if (!id) return "—";
  return id.length > 18 ? id.slice(0, 10) + "…" + id.slice(-4) : id;
}

/* ============================== header ================================== */
function renderHeader() {
  const modelLine = document.getElementById("model-line");
  modelLine.replaceChildren();
  if (!DATA) { modelLine.append("Waiting for first status…"); return; }

  const st = DATA.startup || {};
  const m = (DATA && DATA.metrics) || {};
  // Startup logs are the primary source; vLLM /metrics carries the served
  // model name as a label even when Docker logs are unreachable.
  const model = st.served_model_name || m.model_name || st.model_path || "Unknown model";
  const version = st.version || "unknown version";
  const par = [`TP=${tpSize()}`, `PP=${ppSize()}`, `DP=${dpSize()}`];
  if (dcpSize() > 1) par.push(`DCP=${dcpSize()}`);

  let serviceState, serviceClass;
  if (st.engine_fatal_error) { serviceState = "Engine error"; serviceClass = "crit"; }
  else if (!st.application_ready && Object.keys(st).length) { serviceState = "Starting"; serviceClass = "warn"; }
  else if (st.application_ready) { serviceState = "Ready"; serviceClass = "ok"; }
  else { serviceState = "Unknown"; serviceClass = ""; }

  const src = DATA.source_status || {};
  const kvOk = (src.kvwatch || []).filter(e => e.ok).length;
  const kvTotal = (src.kvwatch || []).length;

  modelLine.append(
    el("strong", { text: model }),
    el("span", { text: "vLLM " + version }),
    el("span", { text: par.join(" · ") }),
    el("span", { class: `pill ${serviceClass}`, text: serviceState, title: "Server readiness (startup log) — not the same as workload health" }),
    el("span", {
      class: `pill ${DATA.snapshot_stale ? (idleSnapshot() ? "" : "warn") : "ok"}`,
      text: DATA.snapshot_stale ? (idleSnapshot() ? "idle · snapshot retained" : "snapshot stale") : "telemetry live",
      title: DATA.snapshot_stale
        ? `Oldest KVWatch snapshot ${fmt.age(DATA.snapshot_age_seconds)} old; per-request detail hidden, global KV derived from vLLM metrics`
        : "KVWatch snapshots are fresh",
    }),
  );

  const pills = document.getElementById("conn-pills");
  pills.replaceChildren();
  const addPill = (ok, label, title) =>
    pills.append(el("span", {
      class: `pill ${ok === null ? "" : ok ? "ok" : "crit"}`,
      title: title || "",
    }, el("span", { class: "dot" }), ok === null ? label + "?" : label));
  addPill(src.vllm_metrics && src.vllm_metrics.ok, "vLLM metrics",
    src.vllm_metrics && src.vllm_metrics.error ? src.vllm_metrics.error : "Prometheus endpoint reachable");
  addPill(kvTotal ? kvOk === kvTotal : null, `KVWatch ${kvOk}/${kvTotal}`,
    (src.kvwatch || []).map(e => `${e.rank}: ${e.ok ? "ok" + (e.stale ? " (stale)" : "") : e.error}`).join("\n"));
  addPill(src.nvml && src.nvml.ok, "NVML",
    src.nvml && src.nvml.error ? src.nvml.error : "GPU telemetry reachable");

  const lastUpd = document.getElementById("last-update");
  const age = Date.now() / 1000 - (DATA.generated_at_unix || 0);
  lastUpd.className = `pill ${age > 5 ? "warn" : "ok"}`;
  lastUpd.textContent = `updated ${fmt.age(Math.max(0, age))} ago`;

  /* scope select (DP replica) */
  const wrap = document.getElementById("scope-select-wrap");
  const sel = document.getElementById("scope-select");
  if (dpSize() > 1) {
    wrap.style.display = "";
    if (sel.options.length !== dpSize() + 1) {
      sel.replaceChildren(el("option", { value: "all", text: `All local workers (DP=${dpSize()})` }));
      for (let r = 0; r < dpSize(); r++) {
        sel.append(el("option", { value: String(r), text: `DP rank ${r}` }));
      }
      sel.addEventListener("change", () => { S.scope = sel.value; renderAll(); });
    }
    if (sel.value !== S.scope) sel.value = S.scope;
  } else {
    wrap.style.display = "none";
  }

  /* config details */
  const grid = document.getElementById("config-grid");
  grid.replaceChildren();
  const cfg = [
    ["model_path", st.model_path], ["architecture", st.resolved_architecture],
    ["served name", st.served_model_name], ["version", st.version],
    ["context limit (max_model_len)", st.max_model_len != null ? Number(st.max_model_len).toLocaleString() : null],
    ["tensor_parallel_size", st.tensor_parallel_size],
    ["pipeline_parallel_size", st.pipeline_parallel_size],
    ["data_parallel_size", st.data_parallel_size],
    ["data_parallel_size_local", st.data_parallel_size_local],
    ["decode_context_parallel_size", st.decode_context_parallel_size],
    ["executor backend", st.distributed_executor_backend],
    ["gpu_memory_utilization", st.gpu_memory_utilization],
    ["scheduler", st.scheduler_class],
    ["KV cache size (log)", st.kv_cache_size_tokens != null ? fmt.k(st.kv_cache_size_tokens) + " tokens" : null],
    ["KV cache mem (log)", st.kv_cache_memory_gib_from_logs != null ? fmt.gib(st.kv_cache_memory_gib_from_logs) : null],
    ["model load (log)", st.model_load_memory_gib != null ? fmt.gib(st.model_load_memory_gib) : null],
    ["CUDA graph pool (log)", st.cuda_graph_pool_memory_gib != null ? fmt.gib(st.cuda_graph_pool_memory_gib) : null],
    ["peak activation (profile)", st.peak_activation_memory_gib != null ? fmt.gib(st.peak_activation_memory_gib) : null],
    ["DFlash2 draft", st.dflash2_loaded ? "loaded" : "not detected"],
    ["startup log cache", src.startup && src.startup.ok ? "cached (60s TTL)" : null],
    ["dashboard uptime", src.dashboard_uptime_seconds != null ? fmt.age(src.dashboard_uptime_seconds) : null],
  ];
  for (const [k, v] of cfg) {
    if (v == null || v === "") continue;
    grid.append(el("div", { text: "" }, el("span", { text: k + ": " }), String(v)));
  }
  const note = document.getElementById("endpoint-note");
  const endpoints = [];
  if (src.vllm_metrics) endpoints.push(`vLLM metrics: ${src.vllm_metrics.ok ? "ok" : "FAIL " + (src.vllm_metrics.error || "")}`);
  for (const e of (src.kvwatch || [])) endpoints.push(`KVWatch rank ${e.rank} (${e.url}): ${e.ok ? "ok" + (e.stale ? " stale" : "") : "FAIL " + (e.error || "")}`);
  if (src.nvml) endpoints.push(`NVML: ${src.nvml.ok ? "ok" : "FAIL " + (src.nvml.error || "")}`);
  note.textContent = endpoints.join("  ·  ");

  /* tab alert badges */
  const badges = document.getElementById("alert-badges");
  badges.replaceChildren();
  const alerts = (DATA && DATA.alerts) || [];
  const crit = alerts.filter(a => a.severity === "critical").length;
  const warn = alerts.filter(a => a.severity === "warning").length;
  if (crit) badges.append(el("span", { class: "badge crit", text: crit + " critical" }));
  if (warn) badges.append(el("span", { class: "badge warn", text: warn + " warning" }));
}

/* ============================ small widgets ============================= */
function kvScopePills() {
  const wrap = el("span", { class: "kv-scope-pills" });
  for (const [key, label, title] of [
    ["per_gpu", "per-GPU", "One worker GPU's shard of the reserved KV pool"],
    ["tp_group", "TP group", "Whole tensor-parallel group (one replica when DP>1)"],
    ["worker", "Worker total", "Sum of all local model-worker GPUs (aggregate; not one GPU)"],
  ]) {
    wrap.append(el("button", {
      class: S.kvScope === key ? "active" : "",
      title,
      text: label,
      onclick: () => { S.kvScope = key; renderAll(); },
    }));
  }
  return wrap;
}

function segbar(segments, total, ariaLabel) {
  if (!(total > 0)) return el("div", { class: "unavailable", text: "Unavailable (no totals reported)" });
  const bar = el("div", { class: "segbar", role: "img", "aria-label": ariaLabel || "" });
  for (const [label, value, color] of segments) {
    if (!(value > 0)) continue;
    bar.append(el("div", {
      class: "seg", title: `${label}: ${fmt.gib(value)}`,
      style: `width:${(value / total) * 100}%`,
      html: `<div style="width:100%;height:100%;background:${color}"></div>`,
    }));
  }
  return bar;
}

/* ============================ line charts =============================== */
function lineChart(containerId, seriesDefs, opts) {
  const host = document.getElementById(containerId);
  if (!host) return;
  host.redraw = () => lineChart(containerId, seriesDefs, opts);
  host.replaceChildren();
  opts = opts || {};
  const H = opts.height || 150;
  const W = Math.max(320, host.clientWidth || 600);
  const padL = 46, padR = 8, padT = 8, padB = 18;

  let tMin = Infinity, tMax = -Infinity, vMin = Infinity, vMax = -Infinity;
  for (const s of seriesDefs) {
    for (const [t, v] of s.points) {
      if (v == null) continue;
      tMin = Math.min(tMin, t); tMax = Math.max(tMax, t);
      vMin = Math.min(vMin, v); vMax = Math.max(vMax, v);
    }
  }
  if (!isFinite(tMin)) {
    host.append(el("div", { class: "unavailable", text: opts.empty || "No samples yet — the dashboard builds history in-process (up to 1 h retention)." }));
    return;
  }
  if (tMax === tMin) tMax = tMin + 1;
  if (vMax === vMin) { vMin = Math.max(0, vMin - 1); vMax = vMax + 1; }
  const fmtY = opts.fmtY || (v => String(Math.round(v)));

  const X = t => padL + (t - tMin) / (tMax - tMin) * (W - padL - padR);
  const Y = v => padT + (1 - (v - vMin) / (vMax - vMin)) * (H - padT - padB);

  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("width", "100%");
  svg.setAttribute("height", String(H));

  const addLine = (x1, y1, x2, y2, stroke, dash, width) => {
    const l = document.createElementNS(svgNS, "line");
    l.setAttribute("x1", x1); l.setAttribute("y1", y1);
    l.setAttribute("x2", x2); l.setAttribute("y2", y2);
    l.setAttribute("stroke", stroke);
    if (dash) l.setAttribute("stroke-dasharray", dash);
    l.setAttribute("stroke-width", width || 1);
    svg.append(l);
  };
  const addPath = (d, stroke, width) => {
    const p = document.createElementNS(svgNS, "path");
    p.setAttribute("d", d);
    p.setAttribute("stroke", stroke);
    p.setAttribute("stroke-width", width || 1.6);
    p.setAttribute("fill", "none");
    p.setAttribute("stroke-linejoin", "round");
    svg.append(p);
  };
  const addText = (x, y, text, anchor, fill, size) => {
    const t = document.createElementNS(svgNS, "text");
    t.setAttribute("x", x); t.setAttribute("y", y);
    t.setAttribute("text-anchor", anchor || "start");
    t.setAttribute("fill", fill || "#7d8698");
    t.setAttribute("font-size", size || 10);
    t.textContent = text;
    svg.append(t);
  };

  for (const f of [0, 0.5, 1]) {
    const y = padT + f * (H - padT - padB);
    addLine(padL, y, W - padR, y, "#2a3040", "3,3", 1);
    addText(padL - 5, y + 3, fmtY(vMin + (1 - f) * (vMax - vMin)), "end");
  }
  addText(padL, H - 4, fmt.time(tMin), "start");
  addText(W - padR, H - 4, fmt.time(tMax), "end");
  if (opts.title) addText(W - padR, padT + 8, opts.title, "end", "#7d8698", 10);

  for (const s of seriesDefs) {
    let d = "", pen = false;
    for (const [t, v] of s.points) {
      if (v == null) { pen = false; continue; }
      d += (pen ? " L" : " M") + X(t).toFixed(1) + " " + Y(v).toFixed(1);
      pen = true;
    }
    if (d) addPath(d, s.color, s.width || 1.6);
    // A single observation has no line segment; keep it visible.
    s.points.forEach(([t, v], i) => {
      if (v == null || (s.points[i - 1]?.[1] != null || s.points[i + 1]?.[1] != null)) return;
      const dot = document.createElementNS(svgNS, "circle");
      dot.setAttribute("cx", X(t)); dot.setAttribute("cy", Y(v));
      dot.setAttribute("r", "3"); dot.setAttribute("fill", s.color);
      svg.append(dot);
    });
  }

  const legend = el("div", { class: "legend" });
  for (const s of seriesDefs) {
    let last = null;
    for (let i = s.points.length - 1; i >= 0; i--) {
      if (s.points[i][1] != null) { last = s.points[i][1]; break; }
    }
    legend.append(el("span", { text: "" },
      el("span", { class: "swatch", style: `background:${s.color}` }),
      s.name + ": ", el("b", { text: (opts.fmtV || (v => String(Math.round(v))))(last) })));
  }
  host.append(svg, legend);
}

function barChart(containerId, buckets, opts) {
  const host = document.getElementById(containerId);
  if (!host) return;
  host.redraw = () => barChart(containerId, buckets, opts);
  host.replaceChildren();
  opts = opts || {};
  if (!buckets || !buckets.length) {
    host.append(el("div", { class: "unavailable", text: opts.empty || "No completed requests in this window yet." }));
    return;
  }
  const H = 150;
  const W = Math.max(320, host.clientWidth || 600);
  const padL = 40, padR = 8, padT = 8, padB = 20;
  const maxC = Math.max(...buckets.map(b => b[1]), 1);
  const n = buckets.length;
  const bw = (W - padL - padR) / n;
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("width", "100%");
  svg.setAttribute("height", String(H));
  const addText = (x, y, text, anchor, fill) => {
    const t = document.createElementNS(svgNS, "text");
    t.setAttribute("x", x); t.setAttribute("y", y);
    t.setAttribute("text-anchor", anchor || "middle");
    t.setAttribute("fill", fill || "#7d8698");
    t.setAttribute("font-size", 10);
    t.textContent = text;
    svg.append(t);
  };
  const addRect = (x, y, w, h, fill) => {
    const r = document.createElementNS(svgNS, "rect");
    r.setAttribute("x", x); r.setAttribute("y", y);
    r.setAttribute("width", Math.max(1, w)); r.setAttribute("height", Math.max(0, h));
    r.setAttribute("fill", fill);
    r.setAttribute("rx", 2);
    svg.append(r);
  };
  addText(padL - 5, padT + 4, fmt.k(maxC), "end");
  addText(padL - 5, H - padB + 3, "0", "end");
  buckets.forEach((b, i) => {
    const [le, count] = b;
    const h = (count / maxC) * (H - padT - padB);
    addRect(padL + i * bw + 1, H - padB - h, bw - 2, h, "#5c88da");
    if (i % Math.ceil(n / 8) === 0 || i === n - 1) {
      addText(padL + i * bw + bw / 2, H - 6, "≤" + fmt.k(le), "middle");
    }
  });
  host.append(svg, el("div", { class: "legend", text: `bucket labels are upper bounds (le); ${fmt.k(buckets.reduce((a, b) => a + b[1], 0))} requests in window` }));
}

/* ============================== alerts ================================== */
function alertsPanel() {
  const panel = el("section", { class: "panel", id: "ov-alerts" });
  const alerts = (DATA && DATA.alerts) || [];
  panel.append(el("h2", { text: "" }, "Alerts",
    el("span", { class: "sub", text: "rule-based; each item shows its evidence" })));
  if (!alerts.length) {
    panel.classList.add("alert-strip");
    panel.replaceChildren(el("strong", { text: "● No active alerts" }),
      el("span", { text: "No configured alert rules triggered." }));
    return panel;
  }
  if (alerts.length === 1 && alerts[0].id === "snapshot_stale" && alerts[0].severity === "info") {
    panel.classList.add("idle-notice");
    panel.replaceChildren(
      el("div", { class: "title", text: `${alerts[0].title} · ${(alerts[0].evidence || []).join(" · ")}` }),
      disclosure("idle-snapshot-info", "About idle snapshots", el("div", { class: "note", text: alerts[0].detail })));
    return panel;
  }
  for (const a of alerts) {
    const icon = a.severity === "critical" ? "▲" : a.severity === "warning" ? "◆" : "●";
    const ev = el("div", { class: "evidence" },
      (a.evidence || []).map(line => el("div", { class: "evline", text: line })));
    panel.append(el("div", { class: `alert ${a.severity}` },
      el("span", { class: "icon", text: icon }),
      el("div", { text: "" },
        el("div", { class: "title", text: a.title }),
        el("div", { class: "detail", text: a.detail }),
        ev,
        el("a", {
          onclick: () => {
            S.tab = a.tab || "diagnostics";
            if (a.anchor) S.anchor = a.anchor;
            setTab(S.tab);
            setTimeout(() => {
              const t = document.getElementById(a.anchor);
              if (t) t.scrollIntoView({ behavior: "smooth", block: "start" });
            }, 60);
          },
          text: `open in ${a.tab === "overview" ? "Overview" : a.tab === "diagnostics" ? "Diagnostics" : "Deep Dive"} →`,
        }),
      )));
  }
  return panel;
}

/* ============================== OVERVIEW ================================ */
function statusBand() {
  const band = el("div", { class: "panel" });
  const st = (DATA && DATA.startup) || {};
  const m = (DATA && DATA.metrics) || {};
  const running = Math.round(m.num_requests_running || 0);
  const waiting = Math.round(m.num_requests_waiting || 0);
  const wc = Math.round(m.waiting_capacity || 0);
  const wd = Math.round(m.waiting_deferred || 0);
  const src = (DATA && DATA.source_status) || {};

  let service, sCls;
  if (st.engine_fatal_error) { service = ["Engine error", "crit"]; }
  else if (st.application_ready) { service = ["Ready", "ok"]; }
  else if (Object.keys(st).length) { service = ["Starting", "warn"]; }
  else { service = ["Unknown", ""]; }

  let workload, wCls;
  if (!src.vllm_metrics || !src.vllm_metrics.ok) { workload = "No request data"; wCls = "warn"; }
  else if (running === 0 && waiting === 0) { workload = "Idle (no active or waiting requests)"; wCls = "ok"; }
  else if (waiting > 0) { workload = `Queued — ${waiting} waiting (${wc} capacity, ${wd} deferred)`; wCls = "warn"; }
  else { workload = `Serving — ${running} active`; wCls = "ok"; }

  const kvOk = (src.kvwatch || []).filter(e => e.ok).length;
  const kvTotal = (src.kvwatch || []).length;
  let telemetry, tCls;
  if (kvTotal && kvOk === kvTotal && !DATA.snapshot_stale) telemetry = ["Live", "ok"];
  else if (kvOk > 0) telemetry = [DATA.snapshot_stale ? `Stale (${fmt.age(DATA.snapshot_age_seconds)})` : "Partial", "warn"];
  else telemetry = ["Down", "crit"];
  if (idleSnapshot()) telemetry = [`Idle · snapshot ${fmt.age(DATA.snapshot_age_seconds)} old`, ""];

  band.append(el("div", { class: "status-band" },
    el("div", { class: "status-item" },
      el("span", { class: "k", text: "Service" }),
      el("span", { class: `v ${service[1]}`, text: service[0], title: "From vLLM startup logs: is the server process serving? A ready server can still have a stalled workload." })),
    el("div", { class: "status-item" },
      el("span", { class: "k", text: "Workload" }),
      el("span", { class: `v ${wCls || "ok"}`, text: workload, title: "From live vLLM request gauges: is the deployment idle, serving, or queued?" })),
    el("div", { class: "status-item" },
      el("span", { class: "k", text: "Telemetry" }),
      el("span", { class: `v ${telemetry[1]}`, text: telemetry[0], title: "KVWatch snapshot freshness (collected inside the scheduler; a stale snapshot while idle is normal)" })),
    el("div", { class: "status-item" },
      el("span", { class: "k", text: "Dashboard refresh" }),
      el("span", { class: "v", text: fmt.age(Math.max(0, Date.now() / 1000 - DATA.generated_at_unix)) + " ago" })),
  ));
  const errors = (DATA && DATA.errors) || [];
  if (errors.length) {
    band.append(el("div", { class: "note crit", style: "margin-top:10px", text: "Collection errors: " + errors.join(" · ") }));
  }
  return band;
}

function requestsPanel() {
  const panel = el("section", { class: "panel", id: "ov-requests" });
  const m = (DATA && DATA.metrics) || {};
  const src = (DATA && DATA.source_status) || {};
  const running = Math.round(m.num_requests_running || 0);
  const waiting = Math.round(m.num_requests_waiting || 0);
  panel.append(el("h2", { text: "" }, "Requests",
    el("span", { class: "sub", text: replica() ? `DP rank ${replica().rank}` : "all local replicas" })));

  if (!src.vllm_metrics || !src.vllm_metrics.ok) {
    panel.append(el("div", { class: "unavailable", text: "vLLM /metrics unreachable. Request counts unavailable." }));
    return panel;
  }

  const wc = Math.round(m.waiting_capacity || 0);
  const wd = Math.round(m.waiting_deferred || 0);

  panel.append(
    el("div", { class: "stat" },
      el("span", { class: "k", text: "Active (running)" }),
      el("span", { class: "v big", text: String(running) })),
    el("div", { class: "stat" },
      el("span", { class: "k", text: "Waiting" }),
      el("span", { class: "v big", text: String(waiting) }),
      waiting > 0
        ? el("span", { class: "hint", text: "" },
            el("span", { class: "chip" + (wc ? " hl" : ""), text: `capacity ${wc}`, title: "Waiting for scheduling capacity (KV pool / batch)" }),
            el("span", { class: "chip" + (wd ? " hl" : ""), text: `deferred ${wd}`, title: "Deferred by transient constraints (LoRA budget, KV transfer, blocked status)" }))
        : el("span", { class: "hint", text: "no queue" })),
  );

  /* oldest waiting request (needs the updated KVWatch fields) */
  const waitingList = scopedWaiting();
  if (waitingList.length) {
    let oldest = waitingList[0];
    for (const r of waitingList) {
      if (r.elapsed_seconds == null) continue;
      if (oldest.elapsed_seconds == null || r.elapsed_seconds > oldest.elapsed_seconds) oldest = r;
    }
    panel.append(el("div", { class: "stat" },
      el("span", { class: "k", text: "Oldest waiting" }),
      el("span", { class: "v", text: fmt.age(oldest.elapsed_seconds) }),
      el("span", { class: "hint id-short", text: "" }, el("code", { text: shortId(oldest.request_id) }))));
  } else if (waiting > 0 && hasWaitingView()) {
    panel.append(el("div", { class: "note", text: "Waiting count is live, but the scheduler waiting-queue view is empty this tick." }));
  } else if (waiting > 0 && !hasWaitingView()) {
    panel.append(el("div", { class: "note", text: "Waiting-request detail (age, prompt length) requires the updated KVWatch scheduler build. Counts remain live from vLLM metrics." }));
  }

  /* 5-minute incident counters */
  const p5 = perfFor(300);
  if (p5 && p5.elapsed_seconds) {
    const bits = [];
    if (p5.preemptions != null) bits.push(`preemptions ${p5.preemptions}`);
    if (p5.failed_requests != null) bits.push(`errors ${p5.failed_requests}`);
    if (p5.aborted_requests != null) bits.push(`aborted ${p5.aborted_requests}`);
    if (p5.completed_requests != null) bits.push(`completed ${p5.completed_requests}`);
    panel.append(el("div", { class: "stat", style: "margin-top:8px" },
      el("span", { class: "k", title: "Deltas of vLLM counters over the last 5 minutes", text: "Last 5 min" }),
      el("span", { class: "hint", text: bits.join(" · ") || "collecting…" })));
  }

  panel.append(el("a", { class: "plain", style: "font-size:.8rem", onclick: () => { S.tab = "diagnostics"; setTab("diagnostics"); },
    text: "Per-request table in Diagnostics →" }));
  return panel;
}

function kvPanel() {
  const panel = el("section", { class: "panel", id: "ov-kv" });
  panel.append(el("h2", { text: "" }, "KV-cache pressure", kvScopePills()));
  const kv = scopedKV();
  if (!kv || kv.total_gib == null) {
    panel.append(el("div", { class: "unavailable", text: "No reserved-KV totals reported (KVWatch layout and vLLM startup log both missing)." }));
    return panel;
  }
  const used = kv.used_gib;
  const total = kv.total_gib;
  const free = kv.free_gib;
  const pct = kv.usage_percent;

  panel.append(segbar([
    ["Occupied KV", used || 0, "var(--kv-active)"],
    ["Available reserved KV", free || 0, "var(--kv-unused)"],
  ], total, "Reserved KV pool occupancy"));

  panel.append(
    el("div", { class: "stat" }, el("span", { class: "k", text: "Occupied" }), el("span", { class: "v big", text: fmt.gib(used) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Reserved capacity" }), el("span", { class: "v", text: fmt.gib(total) })),
    el("div", { class: "stat" }, el("span", { class: "k", title: "Free space within the reserved KV pool, NOT physical VRAM", text: "Available (in pool)" }), el("span", { class: "v", text: fmt.gib(free) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Occupancy" }), el("span", { class: "v", text: fmt.pct(pct) })),
  );
  if (kv.used_blocks != null) {
    panel.append(el("div", { class: "stat" },
      el("span", { class: "k", text: "Physical blocks" }),
      el("span", { class: "hint", text: `${fmt.num(kv.used_blocks)} used / ${fmt.num(kv.total_blocks)} total` })));
  }

  /* sparkline from history */
  panel.append(el("div", { class: "chart", id: "sparkline-kv", style: "margin-top:10px" }));
  const points = (HIST && HIST.series && HIST.series.kv_usage_percent) || [];
  const sparkOpts = {
    height: 70, fmtY: v => v.toFixed(0) + "%", fmtV: v => v == null ? "—" : v.toFixed(1) + "%",
    title: HIST ? "last " + Math.round(HIST.window_seconds / 60) + " min" : undefined,
  };
  queueDraw(() => lineChart("sparkline-kv",
    [{ name: "KV occupancy", color: "#67b7ff", points }], sparkOpts));

  const srcLabel = kv.source === "kvwatch" || kv.source === "kvwatch-multi"
    ? "live KVWatch snapshot"
    : kv.source === "vllm-metrics"
      ? "derived from vLLM metrics (KVWatch snapshot stale)"
      : kv.source;
  panel.append(el("div", { class: "note", text: `${kv.scope_label || ""} · source: ${srcLabel}. This is the reserved KV pool, see Diagnostics → VRAM for physical VRAM.` }));
  return panel;
}

function gpuPanel() {
  const panel = el("section", { class: "panel", id: "ov-gpu" });
  panel.append(el("h2", { text: "" }, "Physical GPU memory",
    el("span", { class: "sub", text: replica() ? `DP rank ${replica().rank}` : "all visible GPUs" })));
  const src = (DATA && DATA.source_status) || {};
  if (!src.nvml || !src.nvml.ok) {
    panel.append(el("div", { class: "unavailable", text: `NVML unavailable (${src.nvml.error || "unknown"})  physical VRAM and utilization are not shown rather than guessed.` }));
    return panel;
  }
  const gpus = scopedGpus();
  if (!gpus.length) { panel.append(el("div", { class: "unavailable", text: "No GPU devices reported." })); return panel; }
  for (const g of gpus) {
    const device = el("div", { class: "gpu-memory-device" },
      el("div", { class: "gpu-memory-heading" },
        el("strong", { text: "GPU " + (g.index != null ? g.index : "?") }),
        el("span", { text: g.name || "" })),
      el("div", { class: "gpu-memory-values" },
        el("div", {}, el("strong", { text: `${g.used_gib == null ? "—" : g.used_gib.toFixed(1)} / ${fmt.gib(g.total_gib)}` }),
          el("small", { text: "Used / total · NVML live" })),
        el("div", {}, el("strong", { text: `${fmt.gib(g.free_gib)} free` }),
          el("small", { text: "Physical memory available" }))));
    if (g.used_gib != null && g.free_gib != null && g.total_gib > 0) {
      device.append(segbar([["Physical VRAM used", g.used_gib, "#a39af4"],
        ["Physical VRAM free", g.free_gib, "#394152"]], g.total_gib, `GPU ${g.index} physical memory usage`));
    }
    device.append(el("div", { class: "note", text: g.gpu_utilization_percent != null
      ? `GPU compute utilization ${g.gpu_utilization_percent.toFixed(0)}%` : "GPU compute utilization unavailable" }));
    panel.append(device);
  }
  const avg = ((DATA && DATA.vram_breakdown) || {}).average_per_gpu || {};
  const preview = el("div", { class: "allocation-preview" },
    el("h3", { text: "VRAM allocation" }),
    el("div", { class: "note", text: "Worker set · average per GPU (all local workers)" }));
  if (avg.total_gib > 0) {
    const { segments } = vramAllocationRows(avg);
    preview.append(segbar(segments, avg.total_gib, "Average physical VRAM allocation across all local workers"));
    const legend = el("div", { class: "allocation-legend" });
    for (const [label, value, color] of segments) {
      if (!(value > 0)) continue;
      legend.append(el("span", { title: `${label}: ${fmt.gib(value)} per GPU` },
        el("span", { class: "swatch", style: `background:${color}` }), label));
    }
    preview.append(legend);
  } else {
    preview.append(el("div", { class: "note", text: "Allocation breakdown unavailable; live GPU totals are shown above." }));
  }
  preview.append(el("button", { class: "pill-btn allocation-link", text: "Allocation details in Diagnostics →", onclick: () => {
    setTab("diagnostics");
    document.getElementById("dg-vram")?.scrollIntoView({ behavior: "smooth", block: "start" });
  } }));
  panel.append(preview,
    el("div", { class: "note", text: "Reserved KV is allocated VRAM, even when empty. High allocation alone is normal; physical free memory is separate from available KV capacity." }));
  return panel;
}

function perfPanel() {
  const panel = el("section", { class: "panel", id: "ov-perf" });
  panel.append(el("h2", {}, "Performance", el("span", { class: "sub", text: "all engines" })));
  const row = (k, v, hint) => el("div", { class: "stat" },
    el("span", { class: "k", title: hint || "", text: k }), el("span", { class: "v", text: v }));
  const headline = (label, value, hint) => el("div", { class: "headline" },
    el("span", { class: "k", text: label }), el("strong", { class: "v", text: value }),
    el("span", { class: "hint", text: hint }));
  const rates = (DATA && DATA.current_throughput) || {};
  const metrics = (DATA && DATA.metrics) || {};
  const metricsLive = !!(DATA && DATA.source_status && DATA.source_status.vllm_metrics && DATA.source_status.vllm_metrics.ok);
  const idle = metricsLive && metrics.num_requests_running === 0 && metrics.num_requests_waiting === 0;
  const rateHint = rates.elapsed_seconds != null
    ? `Latest ${rates.elapsed_seconds.toFixed(1)} s interval · all engines`
    : "Waiting for fresh rate samples";
  const latestTTFT = DATA && DATA.latest_ttft;
  const inputBurst = DATA && DATA.last_input_burst;
  const inputCard = headline("Input throughput · latest interval", fmt.tok1(rates.input_tokens_per_sec), rateHint);
  inputCard.append(el("div", { class: "input-burst" },
    el("span", { class: "k", text: "Last input burst" }),
    el("strong", { class: "burst-value", text: fmt.tok1(inputBurst && inputBurst.tokens_per_sec) }),
    el("span", { class: "hint", text: inputBurst
      ? `Observed ${fmt.age(Math.max(0, DATA.generated_at_unix - inputBurst.observed_at))} ago · averaged over ${inputBurst.interval_seconds.toFixed(1)} s`
      : "No input burst in retained history yet." }),
    el("span", { class: "hint burst-caption", text: "Sampled input activity, not prefill execution speed." })));
  const current = el("section", { class: "performance-section", "aria-label": "Current performance" },
    el("h3", { text: "Current" }),
    el("div", { class: "headline-grid" },
      headline("Output throughput", fmt.tok1(rates.output_tokens_per_sec), rateHint),
      inputCard),
    row("TTFT · latest available p95", fmt.ms(latestTTFT && latestTTFT.p95)),
    el("div", { class: "note", text: latestTTFT
      ? `Last observed ${fmt.time(latestTTFT.observed_at)} · ${fmt.age(Math.max(0, DATA.generated_at_unix - latestTTFT.observed_at))} ago · ${latestTTFT.interval_seconds.toFixed(1)} s sample interval. Retained while idle; not a per-request live value.`
      : "No TTFT observation available in retained history yet." }));
  panel.append(current);

  const winPills = el("span", { class: "window-pills", "aria-label": "Time series window" });
  for (const [w, label] of [[60, "1m"], [300, "5m"], [900, "15m"], [3600, "60m"]]) {
    winPills.append(el("button", {
      class: S.perfWindow === w ? "active" : "", text: label,
      "aria-pressed": String(S.perfWindow === w),
      onclick: () => { S.perfWindow = w; renderAll(); },
    }));
  }
  const secondary = el("section", { class: "performance-section time-series", "aria-label": "Time series performance" },
    el("h3", {}, "Time series", winPills));
  secondary.append(el("label", { class: "active-only-control" },
    el("input", { type: "checkbox", checked: S.activeOnly,
      onchange: event => { S.activeOnly = event.target.checked; renderAll(); } }),
    "Active only",
    el("span", { class: "hint", text: "Exclude idle time from rates" })));
  panel.append(secondary);
  const p = S.activeOnly ? ((DATA && DATA.active_performance) || {})[String(S.perfWindow)] : perfFor(S.perfWindow);
  const hist = (DATA && DATA.history) || {};
  if (!p || !p.elapsed_seconds) {
    secondary.append(el("div", { class: "unavailable",
      text: `Collecting history since ${fmt.time(hist.started_unix)}  windowed statistics need at least two samples.` }));
    return panel;
  }
  secondary.append(
    row("TTFT p50 / p95", `${fmt.ms(p.ttft && p.ttft.p50)} / ${fmt.ms(p.ttft && p.ttft.p95)}`,
      "time_to_first_token_seconds histogram, windowed; — when no completed request in window"),
    row("Inter-token latency p50 / p95", `${fmt.ms(p.itl && p.itl.p50)} / ${fmt.ms(p.itl && p.itl.p95)}`,
      "inter_token_latency_seconds histogram (vLLM ITL)"),
    row("TPOT (per request) p50 / p95", `${fmt.ms(p.tpot && p.tpot.p50)} / ${fmt.ms(p.tpot && p.tpot.p95)}`,
      "request_time_per_output_token_seconds is per-request mean, not the per-token ITL distribution"),
    row("E2E latency p50 / p95", `${fmt.sec(p.e2e_latency && p.e2e_latency.p50)} / ${fmt.sec(p.e2e_latency && p.e2e_latency.p95)}`,
      "e2e_request_latency_seconds"),
    row("Output throughput · " + (S.activeOnly ? "active average" : "window average"), fmt.tok1(p.output_tokens_per_sec),
      "delta of vllm:generation_tokens over the window"),
    row("Input throughput · " + (S.activeOnly ? "active average" : "window average"), fmt.tok1(p.input_tokens_per_sec), S.activeOnly ? "Per second of sampled active time" : "Includes idle time in the selected window"),
    row("Completions", `${p.completed_requests != null ? p.completed_requests : "—"} (${p.completions_per_sec == null ? "—" : (p.completions_per_sec * 60).toFixed(1) + " /min"})`,
      "delta of vllm:request_success (all finished reasons)"),
    row("Queue time p50 / p95", `${fmt.sec(p.queue_time && p.queue_time.p50)} / ${fmt.sec(p.queue_time && p.queue_time.p95)}`,
      "request_queue_time_seconds histogram, windowed"),
    row("Preemptions in window", p.preemptions != null ? fmt.num(p.preemptions) : "—",
      "delta of vllm:num_preemptions; see Diagnostics for per-request counts"),
    row("Prefix-cache hit rate", p.prefix_cache && p.prefix_cache.hit_rate != null ? fmt.pct1(p.prefix_cache.hit_rate) : "—",
      "hits / queries over the window (vllm:prefix_cache_*)"),
    row("Spec-decode acceptance", p.spec_decode && p.spec_decode.acceptance_rate != null ? fmt.pct1(p.spec_decode.acceptance_rate) : "—",
      "accepted / draft tokens — measures draft quality, not speedup"),
  );
  secondary.append(el("div", { class: "note", text: `${S.perfWindow / 60}-minute window · ${Math.round(p.elapsed_seconds)} s available · ${p.samples} samples` }));
  if (S.activeOnly) secondary.append(el("div", { class: "note", text:
    `${p.active_seconds.toFixed(1)} s active across ${p.active_intervals} intervals. Rates exclude idle intervals; latency, counts and token ratios describe events in the selected window. Boundary intervals are included, so active time is approximate.` }));
  secondary.append(specPositionsPanel(false));
  return panel;
}

function specPositionsPanel(detailed) {
  const panel = el(detailed ? "section" : "div", { class: detailed ? "panel" : "spec-positions", id: detailed ? "dd-spec-positions" : "ov-spec-positions" });
  const heading = el(detailed ? "h2" : "strong", { text: "Draft acceptance by position" });
  panel.append(heading);
  if (detailed) {
    const windows = el("span", { class: "window-pills" });
    for (const [w, label] of [[60, "1m"], [300, "5m"], [900, "15m"], [3600, "60m"]]) {
      windows.append(el("button", { text: label, class: S.perfWindow === w ? "active" : "",
        onclick: () => { S.perfWindow = w; renderAll(); } }));
    }
    heading.append(windows);
  }
  const p = perfFor(S.perfWindow);
  const positions = (p && p.spec_positions) || [];
  if (!positions.length) {
    panel.append(el("div", { class: "note", text: "Per-position metrics not available in this window yet." }));
    return panel;
  }
  const bars = el("div", { class: "spec-position-bars" });
  for (const item of positions) {
    const label = `Position ${item.position + 1}: ${fmt.pct1(item.rate)} · ${fmt.num(item.accepted)} accepted / ${fmt.num(item.drafts)} drafts`;
    bars.append(el("div", { class: "spec-position", title: label, "aria-label": label },
      el("span", { text: fmt.pct1(item.rate) }),
      el("div", { class: "spec-position-track" }, item.rate == null ? null :
        el("div", { class: "spec-position-fill", style: `height:${Math.min(100, item.rate * 100)}%` })),
      el("span", { text: "P" + (item.position + 1) })));
  }
  panel.append(bars, el("div", { class: "note", text: `${S.perfWindow / 60}m · accepted at position ÷ drafts · all engines` }));
  if (!detailed) {
    panel.append(el("button", { class: "pill-btn allocation-link", text: "Speculation details →", onclick: () => {
      setTab("deep-dive"); document.getElementById("dd-spec-positions")?.scrollIntoView({ behavior: "smooth", block: "start" });
    } }));
    return panel;
  }
  const table = el("table", { class: "tbl" }, el("thead", {}, el("tr", {},
    ...["Position", "Accepted tokens", "Drafts", "Accepted / drafts"].map(text => el("th", { text })))));
  const body = el("tbody", {});
  for (const item of positions) body.append(el("tr", {},
    ...[String(item.position + 1), fmt.num(item.accepted), fmt.num(item.drafts), fmt.pct1(item.rate)].map(text => el("td", { text }))));
  table.append(body);
  panel.append(el("div", { class: "tbl-wrap" }, table),
    el("div", { class: "note", text: "Windowed counter deltas, pooled by engine/model. Positions 1 onward correspond to metric labels 0 onward. These are accepted tokens per draft at each position, not conditional acceptance among attempts at that position. Missing data, counter resets and zero drafts show —. Position counts are not added to the overall accepted-token counter." }));
  if (p && p.spec_decode) panel.append(el("div", { class: "note", text: `Overall token acceptance: ${fmt.pct1(p.spec_decode.acceptance_rate)} (accepted tokens ÷ draft tokens). Acceptance alone does not measure speedup.` }));
  return panel;
}

function renderOverview() {
  const host = document.getElementById("tab-overview");
  host.replaceChildren(
    statusBand(),
    alertsPanel(),
    el("div", { class: "overview-grid" },
      el("div", { text: "" }, requestsPanel(), perfPanel()),
      el("div", { text: "" }, kvPanel(), gpuPanel())),
  );
}

/* ============================= DIAGNOSTICS ============================== */
function requestSortValue(r, key) {
  const req = r.req || {};
  switch (key) {
    case "context": return Number(req.context_tokens) || 0;
    case "prompt": return Number(req.prompt_tokens) || 0;
    case "generated": return Number(req.output_tokens) || 0;
    case "footprint": return Number(req.referenced_physical_per_gpu_gib) || Number(req.unique_physical_blocks) / 1e9 || 0;
    case "elapsed": return Number(req.elapsed_seconds) || 0;
    case "last_progress": return req.last_progress_seconds_ago == null ? 1e9 : Number(req.last_progress_seconds_ago);
    case "id": return String(req._id || r.id || "");
    default: return 0;
  }
}

function idCell(id, full) {
  return el("span", { text: "" },
    el("code", { class: "id-short", text: shortId(id), title: full || id }),
    el("button", {
      class: "copy-btn", text: "copy",
      title: "Copy full request ID",
      onclick: ev => { ev.stopPropagation(); copyText(full || id, ev.currentTarget); },
    }));
}

function contextCell(req) {
  const ctx = req.context_tokens;
  const limit = contextLimit();
  const span = el("span", { text: "" });
  if (ctx == null) { span.append("—"); return span; }
  span.append(fmt.num(ctx));
  if (limit) {
    const pctv = ctx / Number(limit) * 100;
    span.append(el("span", {
      class: "hint",
      title: "Context-limit usage: current sequence length divided by max_model_len. This is NOT completion progress. Generated token count does not say how close a request is to finishing.",
      text: ` · ${pctv.toFixed(pctv >= 10 ? 1 : 2)}%`,
    }));
  }
  return span;
}

function requestTable() {
  const wrap = el("div", { class: "tbl-wrap" });
  const active = scopedRequests();
  const waiting = scopedWaiting();
  const toggle = el("span", { class: "view-toggle" });
  for (const [view, label] of [["active", `Active ${active.length}`], ["waiting", `Waiting ${waiting.length}`]]) {
    toggle.append(el("button", {
      class: S.reqView === view ? "active" : "",
      text: label,
      onclick: () => { S.reqView = view; renderAll(); },
    }));
  }

  const table = el("table", { class: "tbl" });
  const thead = el("thead", {}, el("tr", {}));
  const trHead = thead.firstChild;

  if (S.reqView === "active") {
    const cols = [
      ["id", "Request ID", false], ["rank", "DP", false], ["state", "State", false],
      ["context", "Context (limit usage)", true], ["prompt", "Prompt", true],
      ["generated", "Generated", true], ["footprint", "KV footprint / GPU", true],
      ["elapsed", "Elapsed", true], ["last_progress", "Last progress", true],
    ];
    for (const [key, label, num] of cols) {
      const arrow = S.sort.key === key ? (S.sort.dir > 0 ? " ↑" : " ↓") : "";
      trHead.append(el("th", {
        class: `sortable${num ? " num" : ""}`, text: label + arrow,
        title: "Click to sort",
        onclick: () => {
          if (S.sort.key === key) S.sort.dir *= -1;
          else S.sort = { key, dir: -1 };
          renderAll();
        },
      }));
    }
    const rows = active.slice().sort((a, b) => {
      const va = requestSortValue(a, S.sort.key), vb = requestSortValue(b, S.sort.key);
      if (va === vb) return String(a.id).localeCompare(String(b.id));
      return (va < vb ? -1 : 1) * S.sort.dir;
    });
    const tbody = el("tbody", {});
    if (!rows.length) {
      tbody.append(el("tr", {}, el("td", { colspan: 9, class: "empty-row",
        text: DATA && DATA.snapshot_stale ? "Per-request detail hidden while the KVWatch snapshot is stale (counts in Overview remain live)." : "No active requests." })));
    }
    for (const r of rows) {
      const req = r.req;
      const selected = S.selected === r.id;
      const row = el("tr", {
        class: `clickable${selected ? " selected" : ""}`,
        onclick: () => { S.selected = r.id; renderAll(); },
      });
      row.append(el("td", {}, idCell(r.id, r.id)));
      row.append(el("td", { class: "num", text: r.rank != null ? String(r.rank) : "?" }));
      row.append(el("td", {
        text: req.state || (hasLifecycle() ? "—" : "n/a"),
        title: req.state ? "Scheduler state from vLLM Request" : "State requires the updated KVWatch build",
      }));
      row.append(el("td", { class: "num" }, contextCell(req)));
      row.append(el("td", { class: "num", text: fmt.num(req.prompt_tokens) }));
      row.append(el("td", { class: "num", text: fmt.num(req.output_tokens) }));
      row.append(el("td", { class: "num", text: fmt.gib(req.referenced_physical_per_gpu_gib),
        title: "Deduplicated physical blocks referenced by this request × physical block size (per GPU). Shared-prefix blocks may be counted for multiple requests." }));
      row.append(el("td", { class: "num", text: fmt.age(req.elapsed_seconds),
        title: req.elapsed_seconds != null ? "now − arrival_time (vLLM Request)" : "Age requires the updated KVWatch build" }));
      row.append(el("td", { class: "num", text: req.last_progress_seconds_ago != null ? fmt.age(req.last_progress_seconds_ago) : "—",
        title: "Output-token movement since last snapshot; — when the field is absent" }));
      tbody.append(row);
    }
    table.append(thead, tbody);
  } else {
    const cols = [
      ["id", "Request ID", false], ["rank", "DP", false], ["state", "State", false],
      ["prompt", "Prompt", true], ["max", "Max tokens", true],
      ["preempt", "Preemptions", true], ["elapsed", "Elapsed in queue", true],
    ];
    for (const [key, label, num] of cols) {
      const arrow = S.waitingSort.key === key ? (S.waitingSort.dir > 0 ? " ↑" : " ↓") : "";
      trHead.append(el("th", {
        class: `sortable${num ? " num" : ""}`, text: label + arrow,
        onclick: () => {
          if (S.waitingSort.key === key) S.waitingSort.dir *= -1;
          else S.waitingSort = { key, dir: -1 };
          renderAll();
        },
      }));
    }
    const tbody = el("tbody", {});
    if (!hasWaitingView()) {
      tbody.append(el("tr", {}, el("td", { colspan: 7, class: "empty-row",
        text: "Waiting-request records require the updated KVWatch scheduler build (waiting_requests field). The live waiting count and its capacity/deferred breakdown remain in Overview." })));
    } else if (!waiting.length) {
      tbody.append(el("tr", {}, el("td", { colspan: 7, class: "empty-row", text: "No waiting requests." })));
    } else {
      const wval = r => {
        switch (S.waitingSort.key) {
          case "prompt": return Number(r.prompt_tokens) || 0;
          case "max": return Number(r.max_tokens) || 0;
          case "preempt": return Number(r.num_preemptions) || 0;
          case "elapsed": return Number(r.elapsed_seconds) || 0;
          case "id": return String(r.request_id || "");
          default: return 0;
        }
      };
      const rows = waiting.slice().sort((a, b) => {
        const va = wval(a), vb = wval(b);
        if (va === vb) return String(a.request_id).localeCompare(String(b.request_id));
        return (va < vb ? -1 : 1) * S.waitingSort.dir;
      });
      for (const r of rows) {
        tbody.append(el("tr", {},
          el("td", {}, idCell(r.request_id, r.request_id)),
          el("td", { class: "num", text: r.dp_rank != null ? String(r.dp_rank) : "?" }),
          el("td", { text: r.state || "—" }),
          el("td", { class: "num", text: fmt.num(r.prompt_tokens) }),
          el("td", { class: "num", text: fmt.num(r.max_tokens) }),
          el("td", { class: "num", text: fmt.num(r.num_preemptions) }),
          el("td", { class: "num", text: fmt.age(r.elapsed_seconds) }),
        ));
      }
    }
    table.append(thead, tbody);
  }
  wrap.append(table);

  const panel = el("section", { class: "panel", id: "dg-requests" });
  panel.append(el("h2", { text: "" }, "Requests", toggle,
    el("span", { class: "sub", text: replica() ? `DP rank ${replica().rank}` : "all local replicas" })));
  panel.append(wrap);
  if (S.reqView === "active") {
    panel.append(el("div", { class: "note", text: "Context = current sequence length; the percentage is context-limit usage (not completion progress). KV footprint = deduplicated physical blocks × block size, per GPU. Click a row for block references and the full cache-group breakdown." }));
  }
  return panel;
}

function historyPanel() {
  const panel = el("section", { class: "panel", id: "dg-history" });
  const winPills = el("span", { class: "window-pills" });
  for (const [w, label] of [[300, "5m"], [900, "15m"], [3600, "1h"]]) {
    winPills.append(el("button", {
      class: S.histWindow === w ? "active" : "",
      text: label,
      onclick: () => { S.histWindow = w; renderAll(); },
    }));
  }
  const histInfo = (DATA && DATA.history) || {};
  panel.append(el("h2", { text: "" }, "Workload & performance history",
    el("span", { class: "sub", text: HIST ? `${HIST.samples} points in window · ${fmt.num(histInfo.samples)} retained (up to 1 h)` : "collecting" }),
    winPills));

  if (!HIST) {
    panel.append(el("div", { class: "unavailable", text: "History is being collected in the dashboard process (up to 1 h retention). Charts appear after a few seconds." }));
    return panel;
  }

  const s = HIST.series;
  const charts = el("div", { class: "chart-grid" });
  const extraCharts = el("div", { class: "chart-grid" });
  const secondaryCharts = disclosure("secondary-charts", "Cache efficiency & preemptions", extraCharts);
  panel.append(charts, secondaryCharts);
  const ch = (id, title, series, opts) => {
    const box = el("div", { class: "chart-card", id: id + "-card" });
    box.append(el("h2", { text: title, style: "font-size:.85rem;margin-bottom:6px" }));
    box.append(el("div", { class: "chart", id }));
    (id === "ch-preempt" || id === "ch-prefix" ? extraCharts : charts).append(box);
    queueDraw(() => lineChart(id, series, opts || {}));
  };

  ch("ch-requests", "Requests (running / waiting)", [
    { name: "running", color: "#4cc38a", points: s.running },
    { name: "waiting", color: "#f4c95d", points: s.waiting },
    { name: "waiting (capacity)", color: "#d65f8d", points: s.waiting_capacity },
  ], { fmtY: v => String(Math.round(v)), fmtV: v => String(Math.round(v || 0)) });

  ch("ch-kv", "KV occupancy % (most-loaded replica, per-GPU pool)", [
    { name: "occupancy", color: "#67b7ff", points: s.kv_usage_percent },
  ], { fmtY: v => v.toFixed(0) + "%", fmtV: v => v == null ? "—" : v.toFixed(1) + "%" });

  ch("ch-ttft", "TTFT (s)", [
    { name: "p50", color: "#67b7ff", points: s.ttft_p50 },
    { name: "p95", color: "#f4a261", points: s.ttft_p95 },
  ], { fmtY: v => fmt.k(v * 1000) + "ms", fmtV: v => v == null ? "—" : v.toFixed(2) + " s" });

  ch("ch-itl", "Inter-token latency (s)", [
    { name: "p50", color: "#67b7ff", points: s.itl_p50 },
    { name: "p95", color: "#f4a261", points: s.itl_p95 },
  ], { fmtY: v => fmt.k(v * 1000) + "ms", fmtV: v => v == null ? "—" : v.toFixed(2) + " s" });

  ch("ch-output", "Output tokens/s", [
    { name: "output tok/s", color: "#4cc38a", points: s.output_tokens_per_sec },
  ], { fmtY: v => String(Math.round(v)), fmtV: v => v == null ? "—" : Math.round(v) + " tok/s" });

  ch("ch-input", "Input tokens/s", [
    { name: "input tok/s", color: "#8b7cf6", points: s.input_tokens_per_sec },
  ], { fmtY: v => String(Math.round(v)), fmtV: v => v == null ? "—" : Math.round(v) + " tok/s" });

  ch("ch-preempt", "Preemptions / min", [
    { name: "preemptions/min", color: "#ff7b72", points: s.preemptions_per_min },
  ], { fmtY: v => String(Math.round(v)), fmtV: v => v == null ? "—" : v.toFixed(1) });

  const utilSeries = Object.entries(s.gpu_util || {}).map(([idx, pts], i) => ({
    name: "GPU " + idx,
    color: ["#67b7ff", "#4cc38a", "#f4a261", "#8b7cf6"][i % 4],
    points: pts,
  }));
  ch("ch-gpuutil", "GPU compute utilization % (per GPU)", utilSeries,
    { fmtY: v => v.toFixed(0) + "%", fmtV: v => v == null ? "—" : v.toFixed(0) + "%" });

  ch("ch-prefix", "Prefix-cache hit rate", [
    { name: "hit rate", color: "#7BD88F", points: s.prefix_hit_rate },
  ], { fmtY: v => (v * 100).toFixed(0) + "%", fmtV: v => v == null ? "—" : (v * 100).toFixed(1) + "%" });

  /* distributions + queue time */
  // Pair related charts without changing their data or sampling windows.
  for (const id of ["ch-requests", "ch-output", "ch-ttft", "ch-itl", "ch-kv", "ch-gpuutil", "ch-input"]) {
    const card = charts.querySelector("#" + id + "-card");
    if (card) charts.append(card);
  }
  const dist = HIST.distributions || {};
  const p = perfFor(S.histWindow);
  const row = el("div", { class: "grid-2" });
  const d1 = el("div", { style: "margin-bottom:16px" });
  d1.append(el("h2", { text: "Prompt tokens per request (window)", style: "font-size:.85rem;margin-bottom:6px" }));
  d1.append(el("div", { class: "chart", id: "dist-prompt" }));
  const d2 = el("div", { style: "margin-bottom:16px" });
  d2.append(el("h2", { text: "Output tokens per request (window)", style: "font-size:.85rem;margin-bottom:6px" }));
  d2.append(el("div", { class: "chart", id: "dist-gen" }));
  row.append(d1, d2);
  panel.append(disclosure("token-distributions", "Token distributions", row));
  queueDraw(() => barChart("dist-prompt", dist.prompt_tokens));
  queueDraw(() => barChart("dist-gen", dist.generation_tokens));

  if (p && p.elapsed_seconds && (p.queue_time || p.prefill_time || p.decode_time)) {
    panel.append(el("div", { class: "stat", style: "margin-top:8px" },
      el("span", { class: "k", text: "Queue time p50 / p95" }),
      el("span", { class: "v", text: `${fmt.sec(p.queue_time && p.queue_time.p50)} / ${fmt.sec(p.queue_time && p.queue_time.p95)}` }),
      el("span", { class: "hint", text: ` · prefill ${fmt.sec(p.prefill_time && p.prefill_time.p50)} p50 · decode ${fmt.sec(p.decode_time && p.decode_time.p50)} p50 (windowed, vLLM phase histograms)` })));
  }
  panel.append(el("div", { class: "note", text: "History is kept in the dashboard process (2 s cadence, up to 1 h). Rates use counter deltas; quantiles use histogram bucket deltas. A vLLM restart clears cumulative counters and is shown as a gap, not a spike." }));
  return panel;
}

function vramAllocationRows(avg) {
  const split = !!avg.model_split_available;
  const dflash = !!avg.dflash2_loaded;
  const segments = [];
  const tableRows = [];
  const addRow = (label, perGpu, kind, note) => {
    tableRows.push([label, perGpu, kind, note]);
    return perGpu;
  };

  if (split) {
    segments.push(["Target model (est.)", addRow("Target-model weights (est.)", avg.target_model_est_gib, "estimated", "checkpoint size ÷ TP; estimate"), "#8b7cf6"]);
    if (avg.speculative_model_est_gib > 0) {
      segments.push([(dflash ? "DFlash2 draft (est.)" : "Draft model (est.)"), addRow(dflash ? "DFlash2 draft weights (est.)" : "Draft/speculative weights (est.)", avg.speculative_model_est_gib, "estimated", "checkpoint size ÷ TP; estimate"), "#7BD88F"]);
    }
    if (avg.extra_model_gib > 0) {
      segments.push(["Extra model/buffers (est.)", addRow("Extra model / buffers (est.)", avg.extra_model_gib, "estimated", "measured model load minus checkpoint estimates"), "#675ab5"]);
    }
  } else {
    segments.push(["Model load", addRow("Combined model load", avg.model_load_gib, "measured", "vLLM 'Model loading took X GiB'"), "#8b7cf6"]);
  }
  segments.push(["vLLM non-model baseline", addRow("vLLM non-model baseline", avg.vllm_non_model_gib, "derived", "consumed (weights+non-torch) minus model load"), "#5c88da"]);
  segments.push(["CUDA graphs", addRow("CUDA graph pool", avg.cuda_graph_gib, "measured", "startup log (graph capture)"), "#f4a261"]);
  segments.push(["Reserved KV pool", addRow("Reserved KV pool", avg.kv_reserved_gib, "measured", "startup KV-cache allocation"), "#3caea3"]);
  segments.push(["Other live/residual", addRow("Other live/runtime residual", avg.other_runtime_gib, "derived", "live used − known allocations (includes non-vLLM device users)"), "#d65f8d"]);
  segments.push(["Physical VRAM free", addRow("Physical VRAM free", avg.free_gib, "measured", "NVML live"), "#394152"]);
  return { segments, tableRows };
}

function vramPanel() {
  const panel = el("section", { class: "panel", id: "dg-vram" });
  panel.append(el("h2", { text: "" }, "VRAM allocation breakdown",
    el("span", { class: "sub", text: "one GPU of the worker set, average unless labeled" })));
  const vram = (DATA && DATA.vram_breakdown) || {};
  const avg = vram.average_per_gpu || {};
  const total = vram.worker_total || {};
  if (!avg.total_gib) {
    panel.append(el("div", { class: "unavailable", text: "No NVML + startup data available, so no allocation breakdown can be built. Nothing below is estimated." }));
    return panel;
  }
  const { segments, tableRows } = vramAllocationRows(avg);

  panel.append(segbar(segments, avg.total_gib, "Physical GPU VRAM allocation"));

  /* table */
  const table = el("table", { class: "tbl" });
  const thead = el("thead", {}, el("tr", {},
    el("th", { text: "Component" }), el("th", { class: "num", text: "Per GPU (GiB)" }),
    el("th", { class: "num", text: `Worker total (${vram.worker_gpu_count || "?"} GPUs)` }),
    el("th", { text: "Kind" }), el("th", { text: "Basis" }),
  ));
  const tbody = el("tbody", {});
  for (const [index, [label, perGpu, kind, note]] of tableRows.entries()) {
    const totKey = {
      "Target-model weights (est.)": "target_model_est_gib",
      "DFlash2 draft weights (est.)": "speculative_model_est_gib",
      "Draft/speculative weights (est.)": "speculative_model_est_gib",
      "Extra model / buffers (est.)": "extra_model_gib",
      "Combined model load": "model_load_gib",
      "vLLM non-model baseline": "vllm_non_model_gib",
      "CUDA graph pool": "cuda_graph_gib",
      "Reserved KV pool": "kv_reserved_gib",
      "Other live/runtime residual": "other_runtime_gib",
      "Physical VRAM free": "free_gib",
    }[label];
    tbody.append(el("tr", {},
      el("td", {}, el("span", { class: "swatch", style: `background:${segments[index][2]}`, "aria-hidden": "true" }), label),
      el("td", { class: "num", text: fmt.gib(perGpu) }),
      el("td", { class: "num", text: fmt.gib(totKey ? total[totKey] : null) }),
      el("td", {}, el("span", { class: `kind ${kind}`, text: kind.toUpperCase() })),
      el("td", { class: "hint", style: "white-space:normal;min-width:260px", text: note }),
    ));
  }
  tbody.append(el("tr", {},
    el("td", { text: "Live physical VRAM used", style: "font-weight:650" }),
    el("td", { class: "num", text: fmt.gib(avg.used_gib) }),
    el("td", { class: "num", text: fmt.gib(total.used_gib) }),
    el("td", {}, el("span", { class: "kind measured", text: "MEASURED" })),
    el("td", { class: "hint", text: "NVML device-wide used" })));
  tbody.append(el("tr", {},
    el("td", { text: "Total physical VRAM", style: "font-weight:650" }),
    el("td", { class: "num", text: fmt.gib(avg.total_gib) }),
    el("td", { class: "num", text: fmt.gib(total.total_gib) }),
    el("td", {}, el("span", { class: "kind measured", text: "MEASURED" })),
    el("td", { class: "hint", text: "NVML" })));
  table.append(thead, tbody);
  panel.append(el("div", { class: "tbl-wrap", style: "margin-top:12px" }, table));

  /* per-replica bars under DP */
  const reps = (DATA && DATA.dp_replicas) || [];
  for (const rep of reps) {
    const repSegs = [];
    const m = rep.target_model_est_gib_avg || 0, s = rep.speculative_model_est_gib_avg || 0,
      e = rep.extra_model_gib_avg || 0, ml = rep.model_load_gib_avg || 0,
      b = rep.vllm_non_model_gib_avg || 0, c = rep.cuda_graph_gib_avg || 0,
      k = rep.kv_reserved_gib_avg || 0, o = rep.other_runtime_gib_avg || 0,
      f = rep.vram_free_gib_avg || 0;
    if (rep.target_model_est_gib_avg != null && m > 0) repSegs.push(["model (est.)", m, "#8b7cf6"]);
    if (s > 0) repSegs.push(["draft (est.)", s, "#7BD88F"]);
    if (e > 0) repSegs.push(["extra (est.)", e, "#675ab5"]);
    if (rep.target_model_est_gib_avg == null || m <= 0) repSegs.push(["model load", ml, "#8b7cf6"]);
    repSegs.push(["baseline", b, "#5c88da"], ["graphs", c, "#f4a261"], ["KV pool", k, "#3caea3"], ["residual", o, "#d65f8d"], ["free", f, "#394152"]);
    const box = el("div", { style: "margin-top:12px" });
    box.append(el("div", { class: "label", style: "color:var(--muted);font-size:.8rem",
      text: `DP rank ${rep.rank} (GPUs ${(rep.gpu_indices || []).join(", ") || "?"}) — average allocation per GPU in this replica` }));
    box.append(segbar(repSegs, rep.vram_total_gib_avg || 0, `DP rank ${rep.rank} VRAM`));
    panel.append(box);
  }

  /* peak activation — deliberately outside the bar */
  panel.append(el("div", { class: "unavailable", style: "margin-top:12px",
    text: `Peak activation from startup profiling: ${fmt.gib(avg.peak_activation_gib)} / GPU (worker total ${fmt.gib(total.peak_activation_gib)}). Historical high-water mark from memory profiling. NOT added to the current-use bar above and not a live allocation.` }));
  panel.append(el("div", { class: "note", text: "“Reserved KV pool” and “Physical VRAM free” are different measurements: the KV pool is reserved but may be partly occupied (see Overview → KV-cache pressure); free physical VRAM is what NVML reports outside all allocations." }));
  return panel;
}

function gpuConfigPanel() {
  const panel = el("section", { class: "panel", id: "dg-gpu" });
  panel.append(el("h2", { text: "" }, "GPU & deployment summary",
    el("span", { class: "sub", text: "per-GPU measurements when NVML is available" })));
  const src = (DATA && DATA.source_status) || {};
  const gpus = scopedGpus();

  if (src.nvml && src.nvml.ok && gpus.length) {
    const table = el("table", { class: "tbl" });
    table.append(el("thead", {}, el("tr", {},
      el("th", { text: "GPU" }), el("th", { text: "Name" }),
      el("th", { class: "num", text: "Used (GiB)" }), el("th", { class: "num", text: "Total (GiB)" }),
      el("th", { class: "num", text: "Free (GiB)" }),
      el("th", { class: "num", text: "Compute util %" }), el("th", { class: "num", text: "Mem util %" }),
    )));
    const tbody = el("tbody", {});
    for (const g of gpus) {
      tbody.append(el("tr", {},
        el("td", { text: "GPU " + g.index }),
        el("td", { class: "hint", text: g.name || "" }),
        el("td", { class: "num", text: fmt.gib(g.used_gib) }),
        el("td", { class: "num", text: fmt.gib(g.total_gib) }),
        el("td", { class: "num", text: fmt.gib(g.free_gib) }),
        el("td", { class: "num", text: g.gpu_utilization_percent != null ? g.gpu_utilization_percent.toFixed(0) : "—" }),
        el("td", { class: "num", text: g.memory_utilization_percent != null ? g.memory_utilization_percent.toFixed(0) : "—" }),
      ));
    }
    table.append(tbody);
    panel.append(el("div", { class: "tbl-wrap" }, table));
  } else {
    panel.append(el("div", { class: "unavailable", text: "Per-GPU measurements unavailable (NVML not reachable in this deployment)." }));
  }

  const st = (DATA && DATA.startup) || {};
  const vram = (DATA && DATA.vram_breakdown) || {};
  const workerCount = vram.worker_gpu_count || (tpSize() * ppSize() * dpSize());
  const summary = [
    ["Model", st.served_model_name || st.model_path || "—"],
    ["vLLM version", st.version || "—"],
    ["Context limit", st.max_model_len != null ? Number(st.max_model_len).toLocaleString() + " tokens" : "—"],
    ["Parallelism", `TP=${tpSize()} · PP=${ppSize()} · DP=${dpSize()}${dcpSize() > 1 ? " · DCP=" + dcpSize() : ""}`],
    ["Local model workers", `${workerCount} (= TP × PP × DP = ${tpSize()} × ${ppSize()} × ${dpSize()})`],
    ["Executor backend", st.distributed_executor_backend || "auto/mp (default)"],
    ["gpu_memory_utilization", st.gpu_memory_utilization != null ? String(st.gpu_memory_utilization) : "—"],
    ["KV cache size (startup log)", st.kv_cache_size_tokens != null ? fmt.k(st.kv_cache_size_tokens) + " tokens" : "—"],
  ];
  const grid = el("div", { class: "config-grid", style: "margin-top:12px" });
  for (const [k, v] of summary) grid.append(el("div", { text: "" }, el("span", { text: k + ": " }), String(v)));
  panel.append(grid);
  panel.append(el("a", { class: "plain", style: "font-size:.8rem", onclick: () => { S.tab = "deep-dive"; setTab("deep-dive"); setTimeout(() => { const t = document.getElementById("dd-topology"); if (t) t.scrollIntoView({ behavior: "smooth" }); }, 60); },
    text: "Full runtime topology & cache layout in Deep Dive →" }));
  return panel;
}

function renderDiagnostics() {
  const host = document.getElementById("tab-diagnostics");
  host.replaceChildren(requestTable(), historyPanel(), vramPanel(), gpuConfigPanel());
  renderDrawer();
}

/* ============================== DEEP DIVE =============================== */
function cacheLayoutPanel() {
  const panel = el("section", { class: "panel", id: "dd-cache" });
  panel.append(el("h2", { text: "" }, "Cache layout & accounting",
    el("span", { class: "sub", text: "representative replica (most occupied under DP)" })));
  const kv = (DATA && DATA.kvwatch) || {};
  const cache = kv.cache || {};
  if (!cache.total_physical_blocks) {
    panel.append(el("div", { class: "unavailable", text: "Cache layout unavailable. KVWatch snapshot missing. The layout (blocks, page sizes, groups) is static after startup, but the dashboard never invents it." }));
    return panel;
  }

  const kvScopeView = scopedKV();
  const chips = [
    ["Physical blocks (per-GPU pool)", cache.used_physical_blocks != null ? `${fmt.num(cache.used_physical_blocks)} / ${fmt.num(cache.total_physical_blocks)}` : "—",
      kvScopeView && kvScopeView.source === "vllm-metrics" ? "used derived from live vLLM usage; total from layout" : "live KVWatch block pool"],
    ["Physical block size / GPU", cache.physical_block_size_per_gpu_mib != null ? cache.physical_block_size_per_gpu_mib.toFixed(2) + " MiB" : "—", "uniform page × max layers per group"],
    ["Page size / layer", cache.uniform_page_size_per_layer_mib != null ? cache.uniform_page_size_per_layer_mib.toFixed(3) + " MiB" : "—", "per-layer KV page"],
    ["Layers per group", cache.max_layers_per_group != null ? String(cache.max_layers_per_group) : "—", "max across groups (group_layer_counts: " + ((cache.group_layer_counts || []).join(", ") || "—") + ")"],
    ["Cache groups", String(cache.cache_group_count != null ? cache.cache_group_count : "—")],
  ];
  const chipRow = el("div", { class: "config-grid" });
  for (const [k, v, hint] of chips) {
    chipRow.append(el("div", { text: "" }, el("span", { text: k + ": " }), el("b", { text: v }),
      hint ? el("div", { class: "hint", text: hint, style: "min-width:0" }) : null));
  }
  panel.append(chipRow);

  /* structured group table with manager-type grouping */
  const groups = cache.groups || [];
  if (groups.length) {
    /* per-group aggregation from live requests (client-side, data already present) */
    const byGroup = {};
    for (const r of scopedRequests()) {
      const reqGroups = (r.req && r.req.groups) || {};
      for (const [gid, g] of Object.entries(reqGroups)) {
        const agg = byGroup[gid] || (byGroup[gid] = { capacity: 0, payload: 0, refs: 0 });
        agg.capacity += Number(g.allocated_token_capacity) || 0;
        agg.payload += Number(g.payload_per_gpu_gib) || 0;
        agg.refs += Number(g.allocated_blocks) || 0;
      }
    }

    const byType = {};
    for (const g of groups) {
      const t = g.manager_type || "Unknown";
      (byType[t] = byType[t] || []).push(g);
    }

    const table = el("table", { class: "tbl" });
    table.append(el("thead", {}, el("tr", {},
      el("th", { text: "Group" }), el("th", { text: "Manager / type" }),
      el("th", { class: "num", text: "Block size (tok)" }), el("th", { class: "num", text: "Layers" }),
      el("th", { class: "num", text: "Payload / block / GPU" }),
      el("th", { class: "num", text: "Block refs (live)" }), el("th", { class: "num", text: "Rounded token capacity (live)" }),
      el("th", { class: "num", text: "Payload / GPU (live)" }),
    )));
    const tbody = el("tbody", {});
    for (const [type, gs] of Object.entries(byType)) {
      if (gs.length > 1) {
        tbody.append(el("tr", {}, el("td", { colspan: 8, class: "hint", style: "background:var(--panel2)",
          text: `${type}: ${gs.length} distinct groups (kept separate. same manager type does not mean the same cache semantics)` })));
      }
      for (const g of gs) {
        const gid = String(g.group_index != null ? g.group_index : "?");
        const agg = byGroup[gid] || {};
        const layerNames = (g.layer_names || []).join(", ");
        tbody.append(el("tr", {},
          el("td", { text: "G" + gid }),
          el("td", { text: g.manager_type || "Unknown", title: layerNames ? "layers: " + layerNames : "" }),
          el("td", { class: "num", text: g.block_size_tokens != null ? String(g.block_size_tokens) : "—" }),
          el("td", { class: "num", text: g.layer_count != null ? String(g.layer_count) : "—", title: layerNames }),
          el("td", { class: "num", text: g.payload_per_block_per_gpu_mib != null ? g.payload_per_block_per_gpu_mib.toFixed(2) + " MiB" : "—" }),
          el("td", { class: "num", text: agg.refs != null ? fmt.num(agg.refs) : (g.tracked_request_count != null ? fmt.num(g.tracked_request_count) + " reqs" : "—"),
            title: "Live block references summed across requests in this group (references, not unique blocks)" }),
          el("td", { class: "num", text: agg.capacity ? fmt.k(agg.capacity) : "—", title: "Sum of per-request rounded capacities in this group — groups overlap over the same sequence, so this is not context length" }),
          el("td", { class: "num", text: agg.payload ? fmt.gib(agg.payload) : "—", title: "Payload (actual layer bytes, no pool padding) referenced by live requests in this group" }),
        ));
      }
    }
    table.append(tbody);
    panel.append(el("div", { class: "tbl-wrap", style: "margin-top:12px" }, table));
  }

  /* accounting distinctions */
  panel.append(el("div", { class: "note", style: "white-space:normal", text:
    "Four distinct quantities are kept separate everywhere: (1) block references: group-level pointers, may repeat physical blocks; " +
    "(2) deduplicated physical blocks: unique block IDs referenced (per request), shared prefixes can still be counted by several requests; " +
    "(3) referenced payload: actual layer bytes, excluding pool padding; (4) reserved physical memory: the whole pool, occupied or not. " +
    "Hybrid layouts (e.g. Mamba + attention) mix different state types in one physical pool: do not treat every byte as conventional attention KV with identical token-to-memory behaviour." }));
  panel.append(el("div", { class: "note", text: `Pool occupancy scope: ${((DATA.kv_scope || {}).per_gpu || {}).scope_label || ""}.` }));
  return panel;
}

function topologyPanel() {
  const panel = el("section", { class: "panel", id: "dd-topology" });
  panel.append(el("h2", { text: "" }, "Runtime topology",
    el("span", { class: "sub", text: "aggregation rules follow the vLLM V1 layout, not one specific screenshot" })));
  const st = (DATA && DATA.startup) || {};
  const vram = (DATA && DATA.vram_breakdown) || {};
  const workerCount = vram.worker_gpu_count || (tpSize() * ppSize() * dpSize());

  const table = el("table", { class: "tbl" });
  table.append(el("thead", {}, el("tr", {}, el("th", { text: "Dimension" }), el("th", { class: "num", text: "Value" }), el("th", { text: "Meaning / aggregation rule" })))
  );
  const rows = [
    ["TP (tensor parallel)", String(tpSize()), "Model sharded across TP worker GPUs inside one replica; KV pool values are per-GPU shards multiplied by TP for group-wide totals."],
    ["PP (pipeline parallel)", String(ppSize()), "Stages across GPU groups; each stage holds its own layers' KV."],
    ["DP (data parallel)", String(dpSize()), "Independent model replicas with independent KV pools. Percentages are never averaged or summed across replicas; absolute bytes are summed per replica."],
    ["DCP (decode context parallel)", String(dcpSize()), "Context parallelism for decode; 1 = disabled."],
    ["Local model workers", String(workerCount), `Derivation: TP × PP × DP = ${tpSize()} × ${ppSize()} × ${dpSize()}; clamped to the GPUs NVML actually sees in this deployment.`],
    ["Executor backend", st.distributed_executor_backend || "auto/mp (default)", "How vLLM launches workers (mp, ray, …)."],
  ];
  const tbody = el("tbody", {});
  for (const [k, v, note] of rows) {
    tbody.append(el("tr", {}, el("td", { text: k }), el("td", { class: "num", text: v }), el("td", { class: "hint", style: "white-space:normal;min-width:320px", text: note })));
  }
  table.append(tbody);
  panel.append(el("div", { class: "tbl-wrap" }, table));

  /* replica -> GPU mapping */
  const reps = (DATA && DATA.dp_replicas) || [];
  if (reps.length) {
    panel.append(el("h4", { style: "margin-top:14px;color:var(--muted);font-size:.8rem;text-transform:uppercase", text: "DP rank → GPU mapping (local worker order)" }));
    const t2 = el("table", { class: "tbl" });
    t2.append(el("thead", {}, el("tr", {},
      el("th", { text: "DP rank" }), el("th", { text: "Engine" }), el("th", { text: "GPUs" }),
      el("th", { class: "num", text: "Running" }), el("th", { class: "num", text: "Waiting" }), el("th", { class: "num", text: "KV %" }),
      el("th", { class: "num", text: "GPU util (avg)" }),
    )));
    const tb2 = el("tbody", {});
    for (const rep of reps) {
      tb2.append(el("tr", {},
        el("td", { text: String(rep.rank) }),
        el("td", { text: "engine=" + rep.engine }),
        el("td", { text: (rep.gpu_indices || []).map(i => "GPU " + i).join(", ") || "—" }),
        el("td", { class: "num", text: String(rep.running) }),
        el("td", { class: "num", text: String(rep.waiting) }),
        el("td", { class: "num", text: fmt.pct(rep.kv_cache_usage_percent) }),
        el("td", { class: "num", text: rep.gpu_utilization_percent_avg != null ? rep.gpu_utilization_percent_avg.toFixed(0) + "%" : "—" }),
      ));
    }
    t2.append(tb2);
    panel.append(el("div", { class: "tbl-wrap" }, t2));
    panel.append(el("div", { class: "note", text: "GPU grouping uses the local worker order reported by the deployment; verify against nvidia-smi on machines where devices may be remapped (e.g. container GPU ordering)." }));
  }

  /* scope boundaries */
  panel.append(el("div", { class: "config-grid", style: "margin-top:12px" },
    el("div", { text: "", style: "min-width:0" }, el("span", { text: "Individual GPU: " }), "one worker device; KV values are its shard of the pool."),
    el("div", { text: "", style: "min-width:0" }, el("span", { text: "TP group: " }), "all TP worker GPUs of one replica; bytes = per-GPU × TP."),
    el("div", { text: "", style: "min-width:0" }, el("span", { text: "Pipeline stage: " }), "one PP slice; only relevant when PP > 1."),
    el("div", { text: "", style: "min-width:0" }, el("span", { text: "DP replica: " }), "one independent model + KV pool (one engine)."),
    el("div", { text: "", style: "min-width:0" }, el("span", { text: "Local deployment: " }), "all local workers; aggregate bytes sum replicas, percentages never."),
  ));

  const dd = el("details", { class: "config", style: "margin-top:10px" });
  dd.append(el("summary", { text: "vLLM DP vs a separate DDP CLI mode" }));
  dd.append(el("div", { class: "note", style: "white-space:normal", text:
    "vLLM's internal data-parallel mode (one server process, N engine cores, one KVWatch endpoint per engine on base port + rank) is NOT the same as launching separate DDP CLI processes. " +
    "This dashboard auto-discovers the internal-DP endpoints by port; externally launched replicas would need explicit KVWATCH_URLS." }));
  panel.append(dd);
  return panel;
}

function lifecyclePanel() {
  const panel = el("section", { class: "panel", id: "dd-lifecycle" });
  panel.append(el("h2", { text: "" }, "Request lifecycle & scheduler",
    el("span", { class: "sub", text: "measured where vLLM / KVWatch expose it; explicit gaps otherwise" })));

  /* state distribution */
  const active = scopedRequests();
  if (active.length && hasLifecycle()) {
    const counts = {};
    for (const r of active) counts[r.req.state || "unknown"] = (counts[r.req.state || "unknown"] || 0) + 1;
    panel.append(el("div", { class: "stat" },
      el("span", { class: "k", text: "Block-holding requests by state" }),
      el("span", { class: "hint", text: Object.entries(counts).map(([k, v]) => `${k} ${v}`).join(" · ") })));
  }

  const waiting = scopedWaiting();
  if (waiting.length) {
    let oldest = waiting[0];
    for (const r of waiting) if ((r.elapsed_seconds || 0) > (oldest.elapsed_seconds || 0)) oldest = r;
    panel.append(el("div", { class: "stat" },
      el("span", { class: "k", text: "Waiting queue" }),
      el("span", { class: "v", text: String(waiting.length) }),
      el("span", { class: "hint", text: `oldest ${fmt.age(oldest.elapsed_seconds)} (${shortId(oldest.request_id)})` })));
  }

  const m = (DATA && DATA.metrics) || {};
  const p5 = perfFor(300);
  const bits = [];
  if (p5 && p5.elapsed_seconds) {
    if (p5.preemptions != null) bits.push(`preemptions (5 min): ${p5.preemptions}`);
    if (p5.failed_requests != null) bits.push(`errors (5 min): ${p5.failed_requests}`);
    if (p5.aborted_requests != null) bits.push(`aborts (5 min): ${p5.aborted_requests}`);
  }
  if (bits.length) {
    panel.append(el("div", { class: "stat" }, el("span", { class: "k", text: "Preemption / failure counters" }), el("span", { class: "hint", text: bits.join(" · ") })));
  }
  const wc = Math.round(m.waiting_capacity || 0), wd = Math.round(m.waiting_deferred || 0);
  panel.append(el("div", { class: "stat" },
    el("span", { class: "k", title: "Deferred waits are transient constraints (LoRA budget, KV transfer, blocked status); capacity waits are KV/batch admission", text: "Waiting by reason" }),
    el("span", { class: "hint", text: `capacity ${wc} · deferred ${wd} (vllm:num_requests_waiting_by_reason)` })));

  const cache = ((DATA && DATA.kvwatch) || {}).cache || {};
  if (cache.free_physical_blocks != null) {
    panel.append(el("div", { class: "stat" },
      el("span", { class: "k", text: "Scheduler capacity (free blocks)" }),
      el("span", { class: "hint", text: `${fmt.num(cache.free_physical_blocks)} free / ${fmt.num(cache.total_physical_blocks)} physical blocks (per-GPU pool, representative replica)` })));
  }

  /* prefix cache */
  const p300 = perfFor(300);
  if (p300 && p300.prefix_cache) {
    const pc = p300.prefix_cache;
    panel.append(el("div", { class: "stat" },
      el("span", { class: "k", text: "Prefix cache (5 min)" }),
      el("span", { class: "hint", text: `hit rate ${pc.hit_rate != null ? (pc.hit_rate * 100).toFixed(1) + "%" : "—"} · ${fmt.k(pc.hits)} hits / ${fmt.k(pc.queries)} queried tokens (vllm:prefix_cache_*)` })));
  }

  /* spec decode */
  if (p300 && p300.spec_decode) {
    const sp = p300.spec_decode;
    panel.append(el("div", { class: "stat" },
      el("span", { class: "k", text: "Speculative decoding (5 min)" }),
      el("span", { class: "hint", text:
        `drafts ${fmt.num(sp.drafts)} · draft tokens ${fmt.k(sp.draft_tokens)} · accepted ${fmt.k(sp.accepted_tokens)} · acceptance ${sp.acceptance_rate != null ? (sp.acceptance_rate * 100).toFixed(1) + "%" : "—"} · accepted/draft ${sp.accepted_tokens_per_draft != null ? sp.accepted_tokens_per_draft.toFixed(2) : "—"} (vllm:spec_decode_*)` })));
    panel.append(el("div", { class: "note", text: "Acceptance rate measures draft quality only. It does not by itself establish a speedup. Compare e2e latency with/without speculation before concluding, or use the metrics provided by your Harness" }));
  }

  /* explicit gaps */
  const gaps = [
    ["Batch composition & token-budget usage", "needs SchedulerOutput capture inside the KVWatch scheduler (planned instrumentation)"],
    ["Cache allocation / reuse / eviction events", "vLLM --kv-cache-metrics (kv_block_lifetime_seconds, kv_block_reuse_gap_seconds, kv_block_idle_before_evict_seconds) — disabled by default; block IDs per request ARE in /api/status"],
    ["Per-request lifecycle tracing (full timeline)", "arrival + last-progress are tracked; full event tracing not collected (prompt/response content is intentionally never stored)"],
    ["Restart detection", "would need Docker events / engine_start counter; a vLLM restart currently appears as counter resets (gaps in rates)"],
  ];
  const limitations = disclosure("lifecycle-limitations", "Collection capabilities & limitations");
  for (const [k, v] of gaps) {
    limitations.append(el("div", { class: "stat" }, el("span", { class: "k", text: k }), el("span", { class: "hint", style: "white-space:normal;min-width:0", text: v })));
  }
  panel.append(limitations);
  return panel;
}

function advancedPanel() {
  const panel = el("section", { class: "panel", id: "dd-advanced" });
  panel.append(el("h2", { text: "Exports & capabilities" }));
  const capabilities = disclosure("capabilities", "Metric availability, sources & planned instrumentation");

  const items = [
    ["NVLink / PCIe topology & traffic", "No data source in this deployment. Would need NVLink state + traffic counters (nvmlDeviceGetNvLinkState / GetNvLinkUtilizationCounter) added to the collector. Not inferred from VRAM traffic volume."],
    ["Benchmark comparison & concurrency sweeps", "Not implemented. Requires running an external benchmark suite against the endpoint and storing results; nothing is stored yet."],
  ];
  for (const [k, v] of items) {
    capabilities.append(el("div", { class: "stat" }, el("span", { class: "k", text: k }), el("span", { class: "hint", style: "white-space:normal;min-width:0", text: v })));
  }

  panel.append(el("h4", { style: "margin-top:14px;color:var(--muted);font-size:.8rem;text-transform:uppercase", text: "Exports (sanitized)" }));
  const dl = el("div", { style: "display:flex;gap:8px;flex-wrap:wrap" });
  dl.append(el("a", { class: "pill-btn", href: "api/status", text: "Download current status JSON" }));
  dl.append(el("a", { class: "pill-btn", href: "api/history?window=3600", text: "Download 1 h history JSON" }));
  panel.append(dl);
  panel.append(el("div", { class: "note", text: "Exports contain only metrics, block IDs and configuration. Never prompt/response content (not collected) and no credentials (the dashboard holds no vLLM API key)." }));

  /* gap registry */
  capabilities.append(el("h4", { text: "Metric availability & sources" }));
  const registry = [
    ["Telemetry freshness & collector health", "kvwatch updated_at_unix + /health + /metrics reachability", "implemented (header pills, stale alert)"],
    ["TTFT / ITL / TPOT / latency distributions", "vLLM /metrics histograms (v0.28.0: time_to_first_token_seconds, inter_token_latency_seconds, request_time_per_output_token_seconds, e2e, queue/inference/prefill/decode time)", "implemented (Overview + Diagnostics history)"],
    ["Input/output throughput & completion rate", "deltas of vllm:prompt_tokens, vllm:generation_tokens, vllm:request_success", "implemented (windowed)"],
    ["Queue duration & oldest waiting request", "vllm:request_queue_time_seconds histogram + KVWatch waiting_requests (new field)", "implemented; waiting view needs updated scheduler build"],
    ["Preemptions / errors / aborts", "vllm:num_preemptions + vllm:request_success{finished_reason}", "implemented"],
    ["Request age & last progress", "new KVWatch fields (arrival_time_unix, last_progress_seconds_ago) from vLLM Request.arrival_time + output-token movement", "implemented; needs updated scheduler build"],
    ["Historical trends", "dashboard in-process ring buffer (2 s cadence, 1 h retention)", "implemented"],
    ["Per-GPU utilization & imbalance", "NVML nvmlDeviceGetUtilizationRates / MemoryInfo", "implemented (per-GPU rows + imbalance info alert)"],
    ["Prefix-cache hit/reuse", "vllm:prefix_cache_queries / hits (+ prompt_tokens_cached)", "implemented (hit rate)"],
    ["Per-position spec-decode acceptance", "vllm:spec_decode_num_accepted_tokens_per_pos_total{position} / spec_decode_num_drafts_total", "implemented: windowed accepted/drafts per position; Overview + Deep Dive"],
    ["Quantization / KV dtype / tokenizer / effective scheduler config", "startup log + /v1/config (not all parsed); scheduler_class parsed", "partially-ish. extend parse_vllm_logs"],
    ["Temperature / power / clocks / throttling", "NVML (nvmlDeviceGetTemperature, GetPowerUsage, GetClockInfo, GetThermalViolationStatus)", "not collected. Add to get_gpu_memory_status() if desired, or use nvtop"],
    ["Request lifecycle tracing (full)", "per-request event timestamps in KVWatch scheduler", "not implemented (privacy: content never stored)"],
    ["Batch composition / token budget", "SchedulerOutput fields captured in KVWatch scheduler", "not implemented. needs scheduler instrumentation"],
    ["Cache eviction / reuse gap histograms", "vLLM --kv-cache-metrics flag (off by default)", "not enabled in this deployment"],
    ["Benchmark-based capacity comparisons", "external benchmark runs", "not implemented"],
  ];
  const table = el("table", { class: "tbl" });
  table.append(el("thead", {}, el("tr", {}, el("th", { text: "Metric" }), el("th", { text: "Data source" }), el("th", { text: "Status" })))
  );
  const tbody = el("tbody", {});
  for (const [k, src, st] of registry) {
    const ok = st.startsWith("implemented") && !st.startsWith("partially");
    tbody.append(el("tr", {},
      el("td", { text: k, style: "white-space:normal;min-width:180px" }),
      el("td", { class: "hint", style: "white-space:normal;min-width:260px", text: src }),
      el("td", { style: "white-space:normal;color:var(--muted)", text: st }),
    ));
  }
  table.append(tbody);
  capabilities.append(el("div", { class: "tbl-wrap", style: "margin-top:8px" }, table));
  panel.append(capabilities);
  return panel;
}

function renderDeepDive() {
  const host = document.getElementById("tab-deep-dive");
  host.replaceChildren(cacheLayoutPanel(), topologyPanel(), lifecyclePanel(), specPositionsPanel(true), advancedPanel());
  renderDrawer();
}

/* =============================== drawer ================================== */
function renderDrawer() {
  const drawer = document.getElementById("drawer");
  const backdrop = document.getElementById("drawer-backdrop");
  if (!S.selected) { drawer.hidden = true; backdrop.hidden = true; return; }

  const found = scopedRequests().find(r => r.id === S.selected);
  drawer.hidden = false; backdrop.hidden = false;
  drawer.replaceChildren();

  drawer.append(el("h3", {},
    el("code", { text: S.selected, style: "font-size:.85rem", title: "full request ID" }),
    el("button", { class: "copy-btn", text: "copy ID", onclick: ev => copyText(S.selected, ev.currentTarget) }),
    el("button", { class: "close", text: "✕ close", onclick: () => { S.selected = null; renderDrawer(); } }),
  ));

  if (!found) {
    drawer.append(el("div", { class: "unavailable", text: "This request is no longer in the active set (finished, or snapshot stale). It remains selected so a new one can replace it." }));
    return;
  }

  const req = found.req;
  const st = (DATA && DATA.startup) || {};
  const limit = st.max_model_len;

  drawer.append(el("section", {},
    el("h4", { text: "Request" }),
    el("div", { class: "stat" }, el("span", { class: "k", text: "DP rank" }), el("span", { class: "v", text: found.rank != null ? String(found.rank) : "?" })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "State" }), el("span", { class: "v", text: req.state || (hasLifecycle() ? "—" : "not reported by this KVWatch build") })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Elapsed" }), el("span", { class: "v", text: fmt.age(req.elapsed_seconds) })),
    el("div", { class: "stat" }, el("span", { class: "k", title: "Output-token movement between snapshots", text: "Last progress" }), el("span", { class: "v", text: req.last_progress_seconds_ago != null ? fmt.age(req.last_progress_seconds_ago) : "—" })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Preemptions" }), el("span", { class: "v", text: fmt.num(req.num_preemptions) })),
  ));

  drawer.append(el("section", {},
    el("h4", { text: "Tokens" }),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Context (limit usage)" }), el("span", { class: "v" }, contextCell(req))),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Prompt" }), el("span", { class: "v", text: fmt.num(req.prompt_tokens) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Generated" }), el("span", { class: "v", text: fmt.num(req.output_tokens) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Computed" }), el("span", { class: "v", text: fmt.num(req.computed_tokens) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Max tokens (cap)" }), el("span", { class: "v", text: fmt.num(req.max_tokens) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Speculative (in flight)" }), el("span", { class: "v", text: req.speculative_tokens != null ? String(req.speculative_tokens) : "—" })),
    limit ? el("div", { class: "note", text: `Context-limit usage = ${fmt.num(req.context_tokens)} / ${Number(limit).toLocaleString()} tokens. This measures position in the context window, not progress toward finishing.` }) : null,
  ));

  drawer.append(el("section", {},
    el("h4", { text: "KV footprint (explicit scope)" }),
    el("div", { class: "stat" }, el("span", { class: "k", title: "Sum of group-level references (may repeat physical blocks)", text: "KV block references" }), el("span", { class: "v", text: fmt.num(req.allocated_blocks) })),
    el("div", { class: "stat" }, el("span", { class: "k", title: "Unique physical block IDs after dedup across cache groups", text: "Unique physical blocks" }), el("span", { class: "v", text: fmt.num(req.unique_physical_blocks) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Shared-block refs" }), el("span", { class: "v", text: fmt.num(req.shared_block_references) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Referenced KV / GPU" }), el("span", { class: "v", text: fmt.gib(req.referenced_physical_per_gpu_gib) })),
    el("div", { class: "stat" }, el("span", { class: "k", text: "Referenced KV TP-wide" }), el("span", { class: "v", text: fmt.gib(req.referenced_physical_tp_gib) })),
    el("div", { class: "stat" }, el("span", { class: "k", title: "Actual layer bytes, no pool padding", text: "Payload / GPU (no padding)" }), el("span", { class: "v", text: fmt.gib(req.payload_per_gpu_gib) })),
    el("div", { class: "note", text: "Referenced physical = unique blocks × physical block size. Summed per-request footprints can exceed global physical usage because shared-prefix blocks are referenced by multiple requests — they are not double-resident." })),
  );

  const groups = Object.entries(req.groups || {});
  if (groups.length) {
    const table = el("table", { class: "tbl" });
    table.append(el("thead", {}, el("tr", {},
      el("th", { text: "Group" }), el("th", { text: "Manager" }), el("th", { class: "num", text: "Refs" }),
      el("th", { class: "num", text: "Rounded cap (tok)" }), el("th", { class: "num", text: "Payload / GPU" }),
      el("th", { class: "num", text: "Phys / GPU" }), el("th", { class: "num", text: "Shared" }),
    )));
    const tbody = el("tbody", {});
    for (const [gid, g] of groups) {
      tbody.append(el("tr", {},
        el("td", { text: "G" + gid }),
        el("td", { text: g.manager_type || "—" }),
        el("td", { class: "num", text: fmt.num(g.allocated_blocks) }),
        el("td", { class: "num", text: fmt.num(g.allocated_token_capacity) }),
        el("td", { class: "num", text: fmt.gib(g.payload_per_gpu_gib) }),
        el("td", { class: "num", text: fmt.gib(g.logical_physical_per_gpu_gib) }),
        el("td", { class: "num", text: fmt.num(g.shared_block_references) }),
      ));
    }
    table.append(tbody);
    const blockIds = req.unique_physical_block_ids || [];
    const det = el("details", { class: "config", style: "margin-top:10px" });
    det.append(el("summary", { text: `Physical block IDs (${blockIds.length})` }));
    det.append(el("div", { class: "mono", style: "font-size:.72rem;line-height:1.6;max-height:180px;overflow:auto",
      text: blockIds.slice(0, 500).join(" ") + (blockIds.length > 500 ? ` … (+${blockIds.length - 500} more)` : "") }));
    drawer.append(el("section", {}, el("h4", { text: "Cache groups" }), el("div", { class: "tbl-wrap" }, table), det));
  }
}

/* Charts are queued and drawn after their panels are attached to the DOM,
   so SVG widths reflect the real container size (detached elements report
   clientWidth 0). */
let pendingDraws = [];
function queueDraw(fn) { pendingDraws.push(fn); }
function flushDraws() {
  const fns = pendingDraws;
  pendingDraws = [];
  for (const fn of fns) { try { fn(); } catch (e) { console.error("chart draw failed", e); } }
}

/* ============================== orchestration =========================== */
function setTab(tab) {
  S.tab = tab;
  for (const t of ["overview", "diagnostics", "deep-dive"]) {
    document.getElementById("tab-" + t).hidden = t !== tab;
    document.querySelector(`.tabs button[data-tab="${t}"]`).classList.toggle("active", t === tab);
  }
  renderAll();
}

function renderAll() {
  if (!DATA) return;
  renderHeader();
  if (S.tab === "overview") renderOverview();
  else if (S.tab === "diagnostics") renderDiagnostics();
  else renderDeepDive();
  flushDraws();
}

function renderDisconnected() {
  const banner = document.getElementById("disconnected-banner");
  banner.hidden = false;
  banner.textContent = `Disconnected from the dashboard API (${Math.round((Date.now() - S.disconnectedSince) / 1000)} s). Last data shown; retrying every 2 s…`;
}

let statusPollInFlight = false;

async function pollStatus() {
  if (statusPollInFlight) return;
  statusPollInFlight = true;

  const banner = document.getElementById("disconnected-banner");
  let phase = "network";

  try {
    const response = await fetch("api/status", {
      cache: "no-store",
    });

    phase = "HTTP";
    if (!response.ok) {
      throw new Error(
        `HTTP ${response.status} ${response.statusText}`
      );
    }

    phase = "response body";
    const text = await response.text();

    phase = "JSON parsing";
    let data;
    try {
      data = JSON.parse(text);
    } catch (error) {
      // Log the error, not the entire potentially sensitive response.
      throw new Error(`Invalid API JSON: ${error.message}`);
    }

    phase = "response validation";
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      throw new Error("Expected a JSON object");
    }
    if (data.status === "error") {
      throw new Error(data.error || "API reported an error");
    }

    DATA = data;
    S.disconnectedSince = null;
    banner.hidden = true;

    phase = "rendering";
    renderAll();
    renderDrawer();
  } catch (error) {
    console.error(`KVWatch status failure (${phase}):`, error);

    banner.hidden = false;

    if (phase === "rendering") {
      banner.textContent =
        `Dashboard rendering failed: ${error.message}. ` +
        `The API response was received successfully.`;
    } else {
      if (!S.disconnectedSince) {
        S.disconnectedSince = Date.now();
      }

      const seconds = Math.round(
        (Date.now() - S.disconnectedSince) / 1000
      );

      banner.textContent =
        `Status refresh failed (${phase}, ${seconds} s): ` +
        `${error.message}. Displayed data may be stale; ` +
        `retrying every 2 s…`;
    }
  } finally {
    statusPollInFlight = false;
  }
}

async function pollHistory() {
  try {
    const r = await fetch("api/history?window=" + S.histWindow, { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    HIST = await r.json();
    if (S.tab === "overview" || S.tab === "diagnostics") renderAll();
  } catch (e) { /* history is secondary; status polling recovers */ }
}

document.querySelectorAll(".tabs button").forEach(btn => {
  btn.addEventListener("click", () => setTab(btn.dataset.tab));
});
window.addEventListener("keydown", ev => {
  if (ev.key === "Escape") { S.selected = null; renderDrawer(); }
});
let resizeTimer = null;
window.addEventListener("resize", () => {
  if (resizeTimer) return;
  resizeTimer = setTimeout(() => {
    resizeTimer = null;
    if (DATA) renderAll();
  }, 250);
});

pollStatus();
setInterval(pollStatus, 2000);
pollHistory();
setInterval(pollHistory, 10000);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
