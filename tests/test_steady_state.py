import unittest

from llm_bench.analysis import steady_state

S = 1_000_000_000


def rows(slots=2, per_slot=3, duration=10):
    """Closed loop with `slots` streams; each request emits one token per second."""
    result = []
    for slot in range(slots):
        for k in range(per_slot):
            send = k * duration * S
            result.append({"request_id": len(result), "status": "ok", "send_ns": send,
                           "terminal_ns": send + duration * S,
                           "events": [{"at_ns": send + (i + 1) * S, "ids": [i]} for i in range(duration)]})
    return result


class SteadyStateTests(unittest.TestCase):
    def test_constant_rate_excludes_ramp_and_drain(self):
        result = steady_state(rows(), 2)
        self.assertAlmostEqual(result["steady_output_tokens_s"], 2.0)
        self.assertEqual(result["steady_window_s"], 19.0)
        self.assertAlmostEqual(result["steady_fraction"], 19 / 30)

    def test_short_or_unsaturated_runs_report_nothing(self):
        empty = {"steady_window_s": None, "steady_output_tokens_s": None, "steady_fraction": None}
        self.assertEqual(steady_state(rows(per_slot=1), 2), empty)
        self.assertEqual(steady_state(rows(duration=2, per_slot=3), 2), empty)
        self.assertEqual(steady_state([], 2), empty)
        self.assertEqual(steady_state(rows(), 0), empty)

    def test_failed_requests_do_not_define_the_window(self):
        data = rows()
        data[0]["status"] = "failed"
        result = steady_state(data, 2)
        # The failed first request no longer anchors the window: it opens later and stays 2 tokens/s.
        self.assertEqual(result["steady_window_s"], 9.0)
        self.assertAlmostEqual(result["steady_output_tokens_s"], 2.0)
