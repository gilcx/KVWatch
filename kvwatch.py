"""
Theres a moderate chance this custom scheduler might break on newer vLLM versions.
At the time of writing, it has been tested and works on vLLM v0.28.0

Best case: GUI-only issues. vLLM & LLM health OK

Worst case: vLLM crashes or does not run. If this happens, go to docker-compose.yml ,
Seek these two lines:       - --scheduler-cls
                            - kvwatch.KVWatchScheduler

and comment them out, or remove them.
This will make vLLM use its default scheduler, instead of this one.

-Chris G.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


logger = logging.getLogger("kvwatch")


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)

    if value is None:
        return default

    try:
        return float(value)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default %s",
            name,
            value,
            default,
        )
        return default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)

    if value is None:
        return default

    try:
        return int(value)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default %s",
            name,
            value,
            default,
        )
        return default


class KVWatchHTTPServer:
    """
    Tiny read-only HTTP server.

    It receives only an immutable-ish cached snapshot provider. It does not
    inspect the live vLLM scheduler or KV-cache manager from the HTTP thread.
    """

    def __init__(
        self,
        snapshot_provider,
        host: str,
        port: int,
    ) -> None:
        self._snapshot_provider = snapshot_provider
        self._host = host
        self._port = port
        self._server: ThreadingHTTPServer | None = None

    def start(self) -> None:
        snapshot_provider = self._snapshot_provider

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                path = self.path.split("?", maxsplit=1)[0]

                if path == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "service": "kvwatch",
                        },
                    )
                    return

                if path in {"/", "/kv-cache"}:
                    self._send_json(200, snapshot_provider())
                    return

                self._send_json(
                    404,
                    {
                        "error": "not found",
                        "endpoints": [
                            "/health",
                            "/kv-cache",
                        ],
                    },
                )

            def _send_json(
                self,
                status_code: int,
                payload: dict[str, Any],
            ) -> None:
                body = json.dumps(
                    payload,
                    indent=2,
                    sort_keys=True,
                ).encode("utf-8")

                self.send_response(status_code)
                self.send_header(
                    "Content-Type",
                    "application/json; charset=utf-8",
                )
                self.send_header(
                    "Content-Length",
                    str(len(body)),
                )
                self.send_header(
                    "Cache-Control",
                    "no-store",
                )
                self.end_headers()
                self.wfile.write(body)

            def log_message(
                self,
                _format: str,
                *_args: object,
            ) -> None:
                # Suppress one log line per polling request.
                return

        try:
            self._server = ThreadingHTTPServer(
                (self._host, self._port),
                Handler,
            )
        except OSError:
            logger.exception(
                "KVWatch failed to bind to %s:%d",
                self._host,
                self._port,
            )
            return

        thread = threading.Thread(
            target=self._server.serve_forever,
            name="kvwatch-http-server",
            daemon=True,
        )
        thread.start()

        logger.info(
            "KVWatch HTTP server listening on http://%s:%d/kv-cache",
            self._host,
            self._port,
        )


class KVWatchScheduler(AsyncScheduler):
    """
    Normal vLLM V1 AsyncScheduler plus a cached KV-allocation snapshot.

    The actual scheduling behavior remains in AsyncScheduler.schedule().
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        self._kvwatch_interval = max(
            _env_float("KVWATCH_INTERVAL_SECONDS", 1.0),
            0.1,
        )
        self._kvwatch_last_update = 0.0
        self._kvwatch_snapshot_lock = threading.Lock()

        # request_id -> (num_output_tokens, monotonic time of last change).
        # Used to derive "seconds since last progress" without any extra
        # instrumentation in the hot path; cleared when a request disappears.
        self._kvwatch_progress: dict[str, tuple[int, float]] = {}

        # In vLLM data-parallel serving, every DP rank runs its own EngineCore
        # process and therefore gets its own KVWatchScheduler instance. vLLM
        # 0.27.0 exposes the engine's DP identity through ParallelConfig's
        # data_parallel_index (equal to data_parallel_rank for this mode).
        parallel_config = getattr(
            self,
            "parallel_config",
            getattr(getattr(self, "vllm_config", None), "parallel_config", None),
        )
        self._kvwatch_dp_rank = int(
            getattr(
                parallel_config,
                "data_parallel_index",
                getattr(parallel_config, "data_parallel_rank", 0),
            )
            or 0
        )
        self._kvwatch_dp_size = max(
            int(getattr(parallel_config, "data_parallel_size", 1) or 1),
            1,
        )
        self._kvwatch_tp_size = max(
            int(getattr(parallel_config, "tensor_parallel_size", 1) or 1),
            1,
        )
        self._kvwatch_pp_size = max(
            int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1),
            1,
        )

        host = os.getenv("KVWATCH_HOST", "0.0.0.0")
        base_port = _env_int("KVWATCH_PORT", 6768)

        # KVWATCH_PORT is the base port. Each DP EngineCore gets a unique
        # read-only endpoint in the same container/network namespace:
        #   DP0 -> base, DP1 -> base+1, ...
        # This prevents the second scheduler from failing with EADDRINUSE.
        self._kvwatch_port = base_port + self._kvwatch_dp_rank

        self._kvwatch_snapshot: dict[str, Any] = {
            "status": "starting",
            "updated_at_unix": time.time(),
            "active_request_count": 0,
            "dp_rank": self._kvwatch_dp_rank,
            "engine": self._kvwatch_dp_rank,
            "kvwatch_port": self._kvwatch_port,
            "parallelism": {
                "tensor_parallel_size": self._kvwatch_tp_size,
                "pipeline_parallel_size": self._kvwatch_pp_size,
                "data_parallel_size": self._kvwatch_dp_size,
            },
            "requests": {},
        }

        self._kvwatch_http = KVWatchHTTPServer(
            snapshot_provider=self._get_kvwatch_snapshot,
            host=host,
            port=self._kvwatch_port,
        )
        self._kvwatch_http.start()

        logger.info(
            "KVWatchScheduler initialized for DP rank %d/%d on port %d; "
            "sampling every %.3f seconds",
            self._kvwatch_dp_rank,
            self._kvwatch_dp_size,
            self._kvwatch_port,
            self._kvwatch_interval,
        )

    def schedule(self, *args: Any, **kwargs: Any):
        """
        Preserve normal vLLM scheduling, then occasionally capture a snapshot.
        """

        scheduler_output = super().schedule(*args, **kwargs)

        now = time.monotonic()

        if now - self._kvwatch_last_update >= self._kvwatch_interval:
            try:
                snapshot = self._build_kvwatch_snapshot()

                with self._kvwatch_snapshot_lock:
                    self._kvwatch_snapshot = snapshot

            except Exception as exc:
                # Monitoring must never be allowed to crash inference.
                logger.exception("KVWatch snapshot failed")

                with self._kvwatch_snapshot_lock:
                    self._kvwatch_snapshot = {
                        "status": "error",
                        "updated_at_unix": time.time(),
                        "error": f"{type(exc).__name__}: {exc}",
                        "active_request_count": 0,
                        "dp_rank": self._kvwatch_dp_rank,
                        "engine": self._kvwatch_dp_rank,
                        "kvwatch_port": self._kvwatch_port,
                        "parallelism": {
                            "tensor_parallel_size": self._kvwatch_tp_size,
                            "pipeline_parallel_size": self._kvwatch_pp_size,
                            "data_parallel_size": self._kvwatch_dp_size,
                        },
                        "requests": {},
                        "waiting_requests": [],
                    }

            self._kvwatch_last_update = now

        return scheduler_output

    def _get_kvwatch_snapshot(self) -> dict[str, Any]:
        with self._kvwatch_snapshot_lock:
            # JSON encode/decode produces a detached copy so the HTTP thread
            # cannot observe or mutate a half-updated nested dictionary.
            return json.loads(json.dumps(self._kvwatch_snapshot))

    def _build_kvwatch_snapshot(self) -> dict[str, Any]:
        kv_manager = self.kv_cache_manager
        coordinator = kv_manager.coordinator
        managers = list(coordinator.single_type_managers)

        requests: dict[str, dict[str, Any]] = {}
        groups: list[dict[str, Any]] = []

        # vLLM 0.25.1 retains cache-group definitions here. Each group lists
        # the model layers sharing one block table.
        kv_cache_config = getattr(
            coordinator,
            "kv_cache_config",
            getattr(kv_manager, "kv_cache_config", None),
        )
        kv_cache_groups = list(
            getattr(kv_cache_config, "kv_cache_groups", []) or []
        )
        group_layer_counts = [
            len(getattr(group, "layer_names", []) or [])
            for group in kv_cache_groups
        ]
        max_layers_per_group = (
            max(group_layer_counts) if group_layer_counts else None
        )

        parallel_config = getattr(
            getattr(self, "vllm_config", None),
            "parallel_config",
            None,
        )
        tensor_parallel_size = getattr(
            parallel_config,
            "tensor_parallel_size",
            None,
        )
        if tensor_parallel_size is None:
            tensor_parallel_size = _env_int(
                "KVWATCH_TENSOR_PARALLEL_SIZE",
                1,
            )
        tensor_parallel_size = max(int(tensor_parallel_size), 1)

        pipeline_parallel_size = max(
            int(getattr(parallel_config, "pipeline_parallel_size", self._kvwatch_pp_size) or 1),
            1,
        )
        data_parallel_size = max(
            int(getattr(parallel_config, "data_parallel_size", self._kvwatch_dp_size) or 1),
            1,
        )
        data_parallel_rank = int(
            getattr(
                parallel_config,
                "data_parallel_index",
                getattr(parallel_config, "data_parallel_rank", self._kvwatch_dp_rank),
            )
            or 0
        )

        # Lifecycle facts for every unfinished request (waiting, running,
        # preempted, grammar-waiting). Request attributes differ across vLLM
        # versions, so everything is read defensively; fields that cannot be
        # read are omitted rather than invented.
        now_unix = time.time()
        lifecycle: dict[str, dict[str, Any]] = {}

        scheduler_requests = getattr(self, "requests", None)
        if isinstance(scheduler_requests, dict):
            for raw_rid, live_request in scheduler_requests.items():
                try:
                    status = getattr(live_request, "status", None)
                    arrival = getattr(live_request, "arrival_time", None)
                    preemptions = getattr(live_request, "num_preemptions", None)
                    max_tokens = getattr(live_request, "max_tokens", None)

                    lifecycle[str(raw_rid)] = {
                        "state": (
                            getattr(status, "name", str(status))
                            if status is not None
                            else None
                        ),
                        "arrival_time_unix": (
                            float(arrival)
                            if isinstance(arrival, (int, float))
                            else None
                        ),
                        "num_preemptions": (
                            int(preemptions)
                            if isinstance(preemptions, int)
                            else None
                        ),
                        "max_tokens": (
                            int(max_tokens) if isinstance(max_tokens, int) else None
                        ),
                    }
                except Exception:  # monitoring must never crash inference
                    continue

        block_pool = getattr(kv_manager, "block_pool", None)
        if block_pool is None and managers:
            block_pool = getattr(managers[0], "block_pool", None)

        total_physical_blocks = getattr(
            block_pool,
            "num_gpu_blocks",
            None,
        )
        if total_physical_blocks is not None:
            total_physical_blocks = int(total_physical_blocks)

        free_physical_blocks: int | None = None
        if block_pool is not None:
            get_num_free_blocks = getattr(
                block_pool,
                "get_num_free_blocks",
                None,
            )
            if callable(get_num_free_blocks):
                free_physical_blocks = int(get_num_free_blocks())

        # page_size_bytes is for one layer. A physical pool block is padded to
        # max_layers_per_group pages in vLLM's uniform-page hybrid layout.
        page_sizes_per_layer_bytes: set[int] = set()
        for manager in managers:
            spec = getattr(manager, "kv_cache_spec", None)
            size = getattr(spec, "page_size_bytes", None)
            if size is not None:
                page_sizes_per_layer_bytes.add(int(size))

        uniform_page_size_per_layer_bytes = (
            next(iter(page_sizes_per_layer_bytes))
            if len(page_sizes_per_layer_bytes) == 1
            else None
        )
        physical_block_size_per_gpu_bytes = (
            uniform_page_size_per_layer_bytes * max_layers_per_group
            if uniform_page_size_per_layer_bytes is not None
            and max_layers_per_group is not None
            else None
        )

        for group_index, manager in enumerate(managers):
            block_size_tokens = int(manager.block_size)
            spec = getattr(manager, "kv_cache_spec", None)
            raw_page_size = getattr(spec, "page_size_bytes", None)
            page_size_per_layer_bytes = (
                int(raw_page_size) if raw_page_size is not None else None
            )

            cache_group = (
                kv_cache_groups[group_index]
                if group_index < len(kv_cache_groups)
                else None
            )
            layer_names = list(
                getattr(cache_group, "layer_names", []) or []
            )
            layer_count = len(layer_names) if cache_group is not None else None
            payload_per_block_per_gpu_bytes = (
                page_size_per_layer_bytes * layer_count
                if page_size_per_layer_bytes is not None
                and layer_count is not None
                else None
            )

            group_request_items = list(manager.req_to_blocks.items())
            groups.append(
                {
                    "group_index": group_index,
                    "manager_type": type(manager).__name__,
                    "block_size_tokens": block_size_tokens,
                    "layer_count": layer_count,
                    "layer_names": layer_names,
                    "page_size_per_layer_bytes": page_size_per_layer_bytes,
                    "page_size_per_layer_mib": (
                        round(page_size_per_layer_bytes / 1024**2, 6)
                        if page_size_per_layer_bytes is not None
                        else None
                    ),
                    "payload_per_block_per_gpu_bytes": (
                        payload_per_block_per_gpu_bytes
                    ),
                    "payload_per_block_per_gpu_mib": (
                        round(payload_per_block_per_gpu_bytes / 1024**2, 6)
                        if payload_per_block_per_gpu_bytes is not None
                        else None
                    ),
                    "physical_block_size_per_gpu_bytes": (
                        physical_block_size_per_gpu_bytes
                    ),
                    "physical_block_size_per_gpu_mib": (
                        round(physical_block_size_per_gpu_bytes / 1024**2, 6)
                        if physical_block_size_per_gpu_bytes is not None
                        else None
                    ),
                    "tracked_request_count": len(group_request_items),
                }
            )

            for request_id, live_blocks in group_request_items:
                real_blocks = [
                    block
                    for block in list(live_blocks)
                    if not bool(getattr(block, "is_null", False))
                ]
                block_ids = [int(block.block_id) for block in real_blocks]
                shared_blocks = [
                    block
                    for block in real_blocks
                    if int(getattr(block, "ref_cnt", 1)) > 1
                ]

                allocated_blocks = len(real_blocks)
                allocated_token_capacity = allocated_blocks * block_size_tokens
                payload_per_gpu_bytes = (
                    allocated_blocks * payload_per_block_per_gpu_bytes
                    if payload_per_block_per_gpu_bytes is not None
                    else None
                )
                logical_physical_per_gpu_bytes = (
                    allocated_blocks * physical_block_size_per_gpu_bytes
                    if physical_block_size_per_gpu_bytes is not None
                    else None
                )
                logical_physical_tp_bytes = (
                    logical_physical_per_gpu_bytes * tensor_parallel_size
                    if logical_physical_per_gpu_bytes is not None
                    else None
                )

                request = requests.setdefault(
                    str(request_id),
                    {
                        "dp_rank": data_parallel_rank,
                        "engine": data_parallel_rank,
                        "prompt_tokens": None,
                        "output_tokens": None,
                        "context_tokens": None,
                        "computed_tokens": None,
                        "speculative_tokens": None,
                        # Sum of references across cache groups. This is useful
                        # for debugging the hybrid cache layout, but it is not
                        # the number of unique physical blocks.
                        "allocated_blocks": 0,
                        # Sum of per-group rounded token capacities. Do NOT use
                        # this as request context length; unlike cache groups
                        # describe the same sequence and therefore overlap.
                        "allocated_token_capacity": 0,
                        "payload_per_gpu_bytes": 0,
                        "payload_bytes_complete": True,
                        "logical_physical_per_gpu_bytes": 0,
                        "logical_physical_tp_bytes": 0,
                        "logical_physical_bytes_complete": True,
                        "shared_block_references": 0,
                        "groups": {},
                    },
                )

                # Pull actual sequence counters from the live vLLM Request.
                # These are the values the dashboard should use for prompt,
                # generated, and current-context token counts instead of trying
                # to infer context length from hybrid KV block groups.
                live_request = self.requests.get(request_id)
                if live_request is None:
                    live_request = self.requests.get(str(request_id))

                if live_request is not None:
                    def request_int_attr(name: str) -> int | None:
                        try:
                            value = getattr(live_request, name, None)
                            return int(value) if value is not None else None
                        except (TypeError, ValueError, AttributeError):
                            return None

                    request["prompt_tokens"] = request_int_attr("num_prompt_tokens")
                    request["output_tokens"] = request_int_attr("num_output_tokens")
                    request["context_tokens"] = request_int_attr("num_tokens")
                    request["computed_tokens"] = request_int_attr("num_computed_tokens")
                    try:
                        spec_ids = getattr(live_request, "spec_token_ids", None)
                        request["speculative_tokens"] = (
                            len(spec_ids) if spec_ids is not None else 0
                        )
                    except (TypeError, AttributeError):
                        request["speculative_tokens"] = None

                # Lifecycle fields (state / age / preemptions / max_tokens)
                # come from the scheduler-wide request table, so they are also
                # available when a request holds no blocks of some groups.
                lifecycle_entry = lifecycle.get(str(request_id))
                if lifecycle_entry is not None:
                    request["state"] = lifecycle_entry.get("state")
                    request["arrival_time_unix"] = lifecycle_entry.get(
                        "arrival_time_unix"
                    )
                    request["num_preemptions"] = lifecycle_entry.get(
                        "num_preemptions"
                    )
                    request["max_tokens"] = lifecycle_entry.get("max_tokens")

                    arrival = lifecycle_entry.get("arrival_time_unix")
                    if isinstance(arrival, (int, float)):
                        request["elapsed_seconds"] = round(
                            now_unix - float(arrival),
                            3,
                        )

                request["groups"][str(group_index)] = {
                    "manager_type": type(manager).__name__,
                    "block_size_tokens": block_size_tokens,
                    "layer_count": layer_count,
                    "page_size_per_layer_bytes": page_size_per_layer_bytes,
                    "page_size_per_layer_mib": (
                        round(page_size_per_layer_bytes / 1024**2, 6)
                        if page_size_per_layer_bytes is not None
                        else None
                    ),
                    "physical_block_size_per_gpu_bytes": (
                        physical_block_size_per_gpu_bytes
                    ),
                    "physical_block_size_per_gpu_mib": (
                        round(physical_block_size_per_gpu_bytes / 1024**2, 6)
                        if physical_block_size_per_gpu_bytes is not None
                        else None
                    ),
                    "allocated_blocks": allocated_blocks,
                    "allocated_token_capacity": allocated_token_capacity,
                    "payload_per_gpu_bytes": payload_per_gpu_bytes,
                    "payload_per_gpu_gib": (
                        round(payload_per_gpu_bytes / 1024**3, 6)
                        if payload_per_gpu_bytes is not None
                        else None
                    ),
                    "logical_physical_per_gpu_bytes": (
                        logical_physical_per_gpu_bytes
                    ),
                    "logical_physical_per_gpu_gib": (
                        round(logical_physical_per_gpu_bytes / 1024**3, 6)
                        if logical_physical_per_gpu_bytes is not None
                        else None
                    ),
                    "logical_physical_tp_bytes": logical_physical_tp_bytes,
                    "logical_physical_tp_gib": (
                        round(logical_physical_tp_bytes / 1024**3, 6)
                        if logical_physical_tp_bytes is not None
                        else None
                    ),
                    "shared_block_references": len(shared_blocks),
                    "block_ids": block_ids,
                }

                request["allocated_blocks"] += allocated_blocks
                request["allocated_token_capacity"] += allocated_token_capacity
                request["shared_block_references"] += len(shared_blocks)

                if payload_per_gpu_bytes is None:
                    request["payload_bytes_complete"] = False
                else:
                    request["payload_per_gpu_bytes"] += payload_per_gpu_bytes

                if logical_physical_per_gpu_bytes is None:
                    request["logical_physical_bytes_complete"] = False
                else:
                    request["logical_physical_per_gpu_bytes"] += (
                        logical_physical_per_gpu_bytes
                    )
                    request["logical_physical_tp_bytes"] += (
                        logical_physical_tp_bytes
                    )

        for request in requests.values():
            # A request can reference the same shared physical block ID through
            # multiple hybrid cache groups. Deduplicate those IDs before
            # attributing physical KV memory to the request.
            unique_block_ids: set[int] = set()
            for group in request.get("groups", {}).values():
                for block_id in group.get("block_ids", []) or []:
                    unique_block_ids.add(int(block_id))

            unique_physical_blocks = len(unique_block_ids)
            request["unique_physical_blocks"] = unique_physical_blocks
            request["unique_physical_block_ids"] = sorted(unique_block_ids)

            referenced_physical_per_gpu_bytes = (
                unique_physical_blocks * physical_block_size_per_gpu_bytes
                if physical_block_size_per_gpu_bytes is not None
                else None
            )
            referenced_physical_tp_bytes = (
                referenced_physical_per_gpu_bytes * tensor_parallel_size
                if referenced_physical_per_gpu_bytes is not None
                else None
            )

            request["referenced_physical_per_gpu_bytes"] = (
                referenced_physical_per_gpu_bytes
            )
            request["referenced_physical_per_gpu_gib"] = (
                round(referenced_physical_per_gpu_bytes / 1024**3, 6)
                if referenced_physical_per_gpu_bytes is not None
                else None
            )
            request["referenced_physical_tp_bytes"] = referenced_physical_tp_bytes
            request["referenced_physical_tp_gib"] = (
                round(referenced_physical_tp_bytes / 1024**3, 6)
                if referenced_physical_tp_bytes is not None
                else None
            )

            if request["payload_bytes_complete"]:
                payload = int(request["payload_per_gpu_bytes"])
                request["payload_per_gpu_gib"] = round(payload / 1024**3, 6)
            else:
                request["payload_per_gpu_bytes"] = None
                request["payload_per_gpu_gib"] = None

            if request["logical_physical_bytes_complete"]:
                per_gpu = int(request["logical_physical_per_gpu_bytes"])
                tp_total = int(request["logical_physical_tp_bytes"])
                request["logical_physical_per_gpu_gib"] = round(
                    per_gpu / 1024**3,
                    6,
                )
                request["logical_physical_tp_gib"] = round(
                    tp_total / 1024**3,
                    6,
                )
            else:
                request["logical_physical_per_gpu_bytes"] = None
                request["logical_physical_per_gpu_gib"] = None
                request["logical_physical_tp_bytes"] = None
                request["logical_physical_tp_gib"] = None

            request["referenced_block_percent"] = (
                round(
                    request["allocated_blocks"]
                    / total_physical_blocks
                    * 100.0,
                    6,
                )
                if total_physical_blocks
                else None
            )

        # "Seconds since last progress" for each block-holding request, from
        # output-token movement between snapshots. Waiting requests have no
        # blocks and are reported via ``waiting_requests`` instead.
        now_mono = time.monotonic()

        for request_id, request in requests.items():
            out_tokens = request.get("output_tokens")

            if not isinstance(out_tokens, int):
                request["last_progress_seconds_ago"] = None
                continue

            progress = self._kvwatch_progress.get(str(request_id))

            if progress is None or out_tokens > progress[0]:
                self._kvwatch_progress[str(request_id)] = (out_tokens, now_mono)
                request["last_progress_seconds_ago"] = 0.0
            else:
                request["last_progress_seconds_ago"] = round(
                    now_mono - progress[1],
                    3,
                )

        # Drop trackers for requests that finished or were removed.
        if len(self._kvwatch_progress) > len(requests):
            seen = set(requests)
            for tracked_id in [
                tracked_id
                for tracked_id in self._kvwatch_progress
                if tracked_id not in seen
            ]:
                self._kvwatch_progress.pop(tracked_id, None)

        # Waiting-queue view: requests that vLLM has admitted but not yet
        # scheduled. They may hold no KV blocks, so they are not part of
        # ``requests`` above. Read-only; attribute names are version-dependent.
        waiting_requests: list[dict[str, Any]] = []
        waiting_queue = getattr(self, "waiting", None)

        if waiting_queue is not None:
            try:
                for live_request in list(waiting_queue):
                    raw_rid = getattr(live_request, "request_id", None)

                    if raw_rid is None:
                        continue

                    request_id = str(raw_rid)
                    lifecycle_entry = lifecycle.get(request_id, {})
                    arrival = lifecycle_entry.get("arrival_time_unix")

                    try:
                        prompt_tokens = getattr(
                            live_request,
                            "num_prompt_tokens",
                            None,
                        )
                    except Exception:
                        prompt_tokens = None

                    waiting_requests.append(
                        {
                            "request_id": request_id,
                            "state": lifecycle_entry.get("state"),
                            "arrival_time_unix": arrival,
                            "elapsed_seconds": (
                                round(now_unix - float(arrival), 3)
                                if isinstance(arrival, (int, float))
                                else None
                            ),
                            "prompt_tokens": (
                                int(prompt_tokens)
                                if isinstance(prompt_tokens, (int, float))
                                else None
                            ),
                            "max_tokens": lifecycle_entry.get("max_tokens"),
                            "num_preemptions": lifecycle_entry.get(
                                "num_preemptions"
                            ),
                        }
                    )
            except Exception:  # monitoring must never crash inference
                waiting_requests = []

        used_physical_blocks: int | None = None
        physical_usage_percent: float | None = None
        if total_physical_blocks is not None and free_physical_blocks is not None:
            used_physical_blocks = total_physical_blocks - free_physical_blocks
            if total_physical_blocks > 0:
                physical_usage_percent = round(
                    used_physical_blocks / total_physical_blocks * 100.0,
                    6,
                )

        def scaled_blocks(blocks: int | None) -> int | None:
            if blocks is None or physical_block_size_per_gpu_bytes is None:
                return None
            return blocks * physical_block_size_per_gpu_bytes

        total_cache_per_gpu_bytes = scaled_blocks(total_physical_blocks)
        free_cache_per_gpu_bytes = scaled_blocks(free_physical_blocks)
        used_cache_per_gpu_bytes = scaled_blocks(used_physical_blocks)
        total_cache_tp_bytes = (
            total_cache_per_gpu_bytes * tensor_parallel_size
            if total_cache_per_gpu_bytes is not None
            else None
        )
        free_cache_tp_bytes = (
            free_cache_per_gpu_bytes * tensor_parallel_size
            if free_cache_per_gpu_bytes is not None
            else None
        )
        used_cache_tp_bytes = (
            used_cache_per_gpu_bytes * tensor_parallel_size
            if used_cache_per_gpu_bytes is not None
            else None
        )

        def gib(value: int | None) -> float | None:
            return round(value / 1024**3, 6) if value is not None else None

        return {
            "status": "ok",
            "updated_at_unix": time.time(),
            "updated_at_iso_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime(),
            ),
            "active_request_count": len(requests),
            "dp_rank": data_parallel_rank,
            "engine": data_parallel_rank,
            "kvwatch_port": self._kvwatch_port,
            "parallelism": {
                "tensor_parallel_size": tensor_parallel_size,
                "pipeline_parallel_size": pipeline_parallel_size,
                "data_parallel_size": data_parallel_size,
            },
            "cache": {
                "total_physical_blocks": total_physical_blocks,
                "free_physical_blocks": free_physical_blocks,
                "used_physical_blocks": used_physical_blocks,
                "physical_usage_percent": physical_usage_percent,
                "cache_group_count": len(managers),
                "group_layer_counts": group_layer_counts,
                "max_layers_per_group": max_layers_per_group,
                "page_sizes_per_layer_bytes": sorted(
                    page_sizes_per_layer_bytes
                ),
                "uniform_page_size_per_layer_bytes": (
                    uniform_page_size_per_layer_bytes
                ),
                "uniform_page_size_per_layer_mib": (
                    round(uniform_page_size_per_layer_bytes / 1024**2, 6)
                    if uniform_page_size_per_layer_bytes is not None
                    else None
                ),
                "physical_block_size_per_gpu_bytes": (
                    physical_block_size_per_gpu_bytes
                ),
                "physical_block_size_per_gpu_mib": (
                    round(physical_block_size_per_gpu_bytes / 1024**2, 6)
                    if physical_block_size_per_gpu_bytes is not None
                    else None
                ),
                "total_cache_per_gpu_bytes": total_cache_per_gpu_bytes,
                "total_cache_per_gpu_gib": gib(total_cache_per_gpu_bytes),
                "free_cache_per_gpu_bytes": free_cache_per_gpu_bytes,
                "free_cache_per_gpu_gib": gib(free_cache_per_gpu_bytes),
                "used_cache_per_gpu_bytes": used_cache_per_gpu_bytes,
                "used_cache_per_gpu_gib": gib(used_cache_per_gpu_bytes),
                "total_cache_tp_bytes": total_cache_tp_bytes,
                "total_cache_tp_gib": gib(total_cache_tp_bytes),
                "free_cache_tp_bytes": free_cache_tp_bytes,
                "free_cache_tp_gib": gib(free_cache_tp_bytes),
                "used_cache_tp_bytes": used_cache_tp_bytes,
                "used_cache_tp_gib": gib(used_cache_tp_bytes),
                "groups": groups,
            },
            "requests": requests,
            "notes": {
                "physical_cache": (
                    "Authoritative occupied cache from the shared physical "
                    "block pool. Per-GPU bytes equal block count times the "
                    "per-layer page size times max layers per cache group."
                ),
                "tp_wide_cache": (
                    "TP-wide values equal per-GPU cache values multiplied by "
                    "tensor_parallel_size."
                ),
                "request_logical_physical": (
                    "Per-request logical allocation counts all blocks referenced "
                    "by the request. Shared prefixes can make summed request "
                    "allocations exceed global physical usage."
                ),
                "request_payload": (
                    "Payload bytes use each group's actual layer count and omit "
                    "padding reserved by the shared physical pool."
                ),
                "allocated_token_capacity": (
                    "Debug-only sum of each cache group's rounded token capacity. "
                    "Unlike groups overlap over the same sequence, so this is not "
                    "request context length. Use request.context_tokens instead."
                ),
                "request_context_tokens": (
                    "Actual current sequence length from vLLM Request.num_tokens. "
                    "Prompt/output token counters come from the same live Request."
                ),
                "request_referenced_physical": (
                    "Unique physical block IDs referenced by the request, deduplicated "
                    "across hybrid cache groups. Shared-prefix blocks can still be "
                    "referenced by more than one request."
                ),
                "request_lifecycle": (
                    "state/arrival_time_unix/elapsed_seconds/num_preemptions/max_tokens "
                    "come from vLLM's live Request objects (vLLM >= 0.10 style V1 "
                    "Request). last_progress_seconds_ago is derived by KVWatch from "
                    "output-token movement between snapshots and only covers requests "
                    "that hold blocks. Omitted when an attribute is unavailable."
                ),
                "waiting_requests": (
                    "Requests admitted but not yet scheduled (vLLM scheduler waiting "
                    "queue). They hold no KV blocks and are separate from the "
                    "block-holding requests map. Absent on older KVWatch builds."
                ),
            },
            "waiting_requests": waiting_requests,
        }