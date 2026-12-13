import unittest
from types import SimpleNamespace
from kvwatch_v2.completed import FinishedRequests


def request(rid):
    return SimpleNamespace(request_id=rid, arrival_time=10, num_prompt_tokens=10,
                           num_output_tokens=5, num_computed_tokens=15,
                           status=SimpleNamespace(name="FINISHED_STOPPED"))


class CompletionTests(unittest.TestCase):
    def test_reactivation_and_bounds(self):
        h = FinishedRequests(limit=2)
        for rid in ("a", "b", "a", "c"):
            r = request(rid)
            h.begin(r)
            self.assertNotIn(rid, [row["id"] for row in h.rows])
            h.finish(r, None, {}, 12)
        self.assertEqual([r["id"] for r in h.rows], ["c", "a"])
        self.assertIsNone(h.rows[0]["peak_bytes"])
        self.assertIsNone(h.rows[0]["output_rate"])
        self.assertIsNone(h.rows[0]["ttft"])

    def test_observed_peak_and_batched_rates(self):
        h = FinishedRequests()
        r = request("a")
        h.begin(r)
        t = h.active["a"]
        t.arrival_mono = 10
        t.scheduled = 11
        t.emitted(2, 12, SimpleNamespace(num_computed_tokens=8))
        t.emitted(3, 13)
        t.observe_blocks(8)
        h.finish(r, 2, {"bytes_per_block": 64, "reserved_bytes_per_gpu": 1024}, 13)
        row = h.rows[0]
        self.assertEqual((row["ttft"], row["output_rate"], row["seconds"]), (2, 3, 3))
        self.assertEqual((row["computed"], row["computed_rate"]), (8, 8))
        self.assertEqual((row["peak_bytes"], row["peak_percent"]), (512, 50))

    def test_missing_or_multi_input_prefill(self):
        for stats, multi in ((None, False), (SimpleNamespace(num_computed_tokens=8), True)):
            h = FinishedRequests()
            r = request("a")
            h.begin(r)
            t = h.active["a"]
            t.scheduled = 10
            t.emitted(1, 11, stats)
            t.multi_input = multi
            h.finish(r, None, {}, 12)
            self.assertIsNone(h.rows[0]["computed"])
            self.assertIsNone(h.rows[0]["computed_rate"])

    def test_live_prefill_excludes_pending_and_cached_tokens(self):
        h = FinishedRequests()
        r = request("a")
        h.begin(r)
        trace = h.active["a"]
        trace.scheduled = 1
        r.prefill_stats = SimpleNamespace(num_cached_tokens=4)
        r.num_computed_tokens = 10
        r.num_in_flight_tokens = 3
        h.record_prefill(trace, trace.completed_chunk(r))
        self.assertEqual(h.prefill_tokens, 3)
        h.record_prefill(trace, trace.completed_chunk(r))
        h.record_prefill(trace, 2)
        self.assertEqual(h.prefill_tokens, 3)
        h.begin(request("b"))
        h.record_prefill(h.active["b"], 7)
        self.assertEqual(h.prefill_tokens, 10)
        r.num_in_flight_tokens = 0
        self.assertIsNone(trace.completed_chunk(r))
        trace.emitted(1, 4, SimpleNamespace(num_computed_tokens=6))
        h.record_prefill(trace, trace.computed_prompt)
        h.finish(r, None, {}, 5)
        self.assertEqual(h.prefill_tokens, 13)
        self.assertEqual(h.rows[0]["computed_rate"], 2)
