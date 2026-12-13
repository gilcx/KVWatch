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
    computed_prompt: int | None = None
    counted_prompt: int = 0
    first_batch: int = 0
    generated: int = 0
    peak_blocks: int | None = None
    multi_input: bool = False

    def emitted(self, count, now, prefill_stats=None):
        if count:
            if self.first_output is None:
                self.first_output = now
                self.first_batch = count
                self.computed_prompt = getattr(prefill_stats, "num_computed_tokens", None)
            self.last_output = now
            self.generated += count

    def prefill_rate(self, tokens, now):
        if self.multi_input or tokens is None or self.scheduled is None or now <= self.scheduled:
            return None
        return tokens / (now - self.scheduled)

    def completed_chunk(self, request):
        # vLLM advances its cursor at dispatch, including prefix grants.
        stats = getattr(request, "prefill_stats", None)
        cached = getattr(stats, "num_cached_tokens", None)
        pending = getattr(request, "num_in_flight_tokens", None)
        if cached is None or pending is None or getattr(request, "num_preemptions", 0):
            return None
        confirmed = request.num_computed_tokens - pending
        if cached < confirmed < self.prompt:
            return confirmed - cached
        return None

    def observe_blocks(self, blocks):
        if blocks is not None:
            self.peak_blocks = max(self.peak_blocks or 0, blocks)


class FinishedRequests:
    def __init__(self, limit=100):
        self.limit = limit
        self.active = {}
        self.finished = OrderedDict()
        self.rows = ()
        self.prefill_tokens = 0

    def record_prefill(self, trace, tokens):
        # Progress is cumulative for this request. The final native total
        # contributes only the remainder after confirmed partial chunks.
        if trace.multi_input or tokens is None or tokens <= trace.counted_prompt:
            return
        self.prefill_tokens += tokens - trace.counted_prompt
        trace.counted_prompt = tokens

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
        computed = None if trace.multi_input else trace.computed_prompt
        computed_rate = trace.prefill_rate(computed, trace.first_output)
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
