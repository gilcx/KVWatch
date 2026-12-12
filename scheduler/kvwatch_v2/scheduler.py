import json
import logging
import os
import time
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from .completed import FinishedRequests
from .http import listen
from .snapshot import cache_layout, sample

log = logging.getLogger(__name__)


class KVWatchScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.watch_enabled = False
        self.history = FinishedRequests()
        self.watch_computed_base = 0
        try:
            self.watch_rank = self.parallel_config.data_parallel_index
            self.watch_layout = cache_layout(self.kv_cache_manager)
            self.watch_interval = max(0.1, float(os.getenv("KVWATCH_INTERVAL_SECONDS", "1")))
            self.watch_next = 0
            self.watch_snapshot = sample(self, self.watch_layout)
            port = int(os.getenv("KVWATCH_PORT", "6768")) + self.watch_rank
            listen(os.getenv("KVWATCH_HOST", "127.0.0.1"), port, self._published_snapshot)
            self.watch_enabled = True
        except Exception:
            log.exception("KVWatch telemetry initialization failed")

    def _computed_total(self):
        """Cumulative prompt tokens the GPU computed since this engine started.

        Base counts finished requests; the live snapshot adds whatever the
        active requests have computed so far. Updates every sample, unlike
        vLLM's Prometheus counters, which only flush when output starts.
        """
        return self.watch_computed_base + sum(
            row.get("computed") or 0 for row in self.watch_snapshot.get("requests", [])
        )

    def _published_snapshot(self):
        snapshot = {**self.watch_snapshot, "completed": self.history.rows,
                    "computed_total": self._computed_total()}
        if snapshot.get("requests") and self.history.rows:
            finished = {row["id"] for row in snapshot["completed"]}
            snapshot["requests"] = [r for r in snapshot["requests"] if r["id"] not in finished]
        directory = os.getenv("KVWATCH_RUN_DIR")
        if not directory or "layout" not in snapshot:
            return snapshot
        profiles = {}
        for path in Path(directory).glob(f"{self.watch_rank}-*.json"):
            try:
                uuid = path.stem.split("-", 1)[1]
                profiles[uuid] = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
        return {**snapshot, "layout": {**snapshot["layout"], "workers": profiles}}

    def add_request(self, request):
        new = request.request_id not in self.requests
        result = super().add_request(request)
        if new and self.watch_enabled:
            self.history.begin(request)
            trace = self.history.active[request.request_id]
            trace.arrival_mono = request.arrival_time - (time.time() - time.monotonic())
        return result

    def _update_request_as_session(self, session, update):
        result = super()._update_request_as_session(session, update)
        trace = self.history.active.get(session.request_id)
        if trace is not None:
            trace.multi_input = True
            trace.prompt += len(update.prompt_token_ids or ())
        return result

    def _update_request_with_output(self, request, new_token_ids, *args, **kwargs):
        result = super()._update_request_with_output(request, new_token_ids, *args, **kwargs)
        trace = self.history.active.get(request.request_id)
        if trace is not None and result[0]:
            trace.emitted(len(result[0]), time.monotonic())
        return result

    def _free_request(self, request, *args, **kwargs):
        if request.request_id in self.history.active:
            self.watch_computed_base += getattr(request, "num_computed_tokens", 0) or 0
            try:
                groups = self.kv_cache_manager.get_blocks(request.request_id).blocks
                blocks = len({b.block_id for group in groups for b in group if not b.is_null})
            except Exception:
                blocks = None
            try:
                self.history.finish(request, blocks, self.watch_layout, time.time())
            except Exception:
                log.exception("KVWatch completion unavailable")
        return super()._free_request(request, *args, **kwargs)

    def schedule(self, *args, **kwargs):
        result = super().schedule(*args, **kwargs)
        if self.watch_enabled and result.scheduled_new_reqs:
            now = time.monotonic()
            for admission in result.scheduled_new_reqs:
                trace = self.history.active.get(admission.req_id)
                if trace is not None and trace.scheduled is None:
                    trace.scheduled = now
        if self.watch_enabled and time.monotonic() >= self.watch_next:
            self.watch_next = time.monotonic() + self.watch_interval
            try:
                self.watch_snapshot = sample(self, self.watch_layout)
                for row in self.watch_snapshot["requests"]:
                    trace = self.history.active.get(row["id"])
                    if trace is not None:
                        trace.observe_blocks(row.get("unique_blocks"))
            except Exception as exc:
                if "error" not in self.watch_snapshot:
                    log.exception("KVWatch sampling failed")
                self.watch_snapshot = {"schema": 2, "error": type(exc).__name__}
        return result
