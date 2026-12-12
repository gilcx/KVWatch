"""Bounded, scheduler-owned history. HTTP readers see immutable publications."""

from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class Trace:
    arrival: float
    prompt: int
    arrival_mono: float | None = None
    scheduled: float | None = None
    first_output: float | None = None
    last_output: float | None = None
    first_batch: int = 0
    generated: int = 0
    peak_blocks: int | None = None
    multi_input: bool = False

    def emitted(self, count, now):
        if count:
            if self.first_output is None:
                self.first_output = now
                self.first_batch = count
            self.last_output = now
            self.generated += count

    def observe_blocks(self, blocks):
        if blocks is not None:
            self.peak_blocks = max(self.peak_blocks or 0, blocks)


class FinishedRequests:
    def __init__(self, limit=100):
        self.limit = limit
        self.active = {}
        self.finished = OrderedDict()
        self.rows = ()

    def begin(self, request):
        self.active[request.request_id] = Trace(request.arrival_time, request.num_prompt_tokens)
        if self.finished.pop(request.request_id, None) is not None:
            self.publish()

    def publish(self):
        self.rows = tuple(reversed(self.finished.values()))

    def finish(self, request, blocks, layout, now):
        trace = self.active.pop(request.request_id, None)
        if trace is None:
            return
        trace.observe_blocks(blocks)
        size = layout.get("bytes_per_block")
        reserved = layout.get("reserved_bytes_per_gpu")
        peak = trace.peak_blocks * size if size and trace.peak_blocks is not None else None
        ttft = output_rate = None
        if trace.first_output is not None and trace.arrival_mono is not None:
            ttft = trace.first_output - trace.arrival_mono
        computed = getattr(request, "num_computed_tokens", None)
        computed_rate = None
        if (
            not trace.multi_input
            and trace.first_output is not None
            and trace.scheduled is not None
            and trace.first_output > trace.scheduled
            and computed is not None
        ):
            computed_rate = computed / (trace.first_output - trace.scheduled)
        if not trace.multi_input and trace.first_output is not None:
            if trace.last_output > trace.first_output:
                output_rate = (trace.generated - trace.first_batch) / (trace.last_output - trace.first_output)
        self.finished[request.request_id] = {
            "id": request.request_id, "finished": now, "seconds": max(0, now - trace.arrival),
            "reason": request.status.name.removeprefix("FINISHED_").lower(),
            "prompt": trace.prompt, "output": trace.generated if trace.multi_input else request.num_output_tokens,
            "peak_bytes": peak, "peak_percent": 100 * peak / reserved if peak is not None and reserved else None,
            "ttft": ttft, "output_rate": output_rate,
            "computed": computed, "computed_rate": computed_rate,
        }
        self.finished.move_to_end(request.request_id)
        if len(self.finished) > self.limit:
            self.finished.popitem(last=False)
        self.publish()
