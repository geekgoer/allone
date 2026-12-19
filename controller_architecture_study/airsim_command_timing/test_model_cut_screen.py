"""Small counterexamples for the offline development screen."""

import unittest

import numpy as np

from .model_cut_screen import MODELS, compare_orders, model_tables, trace_rows
from .seven_segment.seven_state_study import group_state


class ModelScreenTests(unittest.TestCase):
    def test_trend_meaning_and_mirror(self):
        # Outward, recovering, within deadband, then below thresholds or invalid.
        x = np.array([.4, .4, .4, .4, .4, .4, .01, .4])
        v = np.array([.2, -.2, -.01, .5, -.5, .01, .01, .5])
        for sign in (1, -1):
            data = dict(ey=sign*x, vy=sign*v, tilt=np.array([0,0,0,0,0,8,0,0]),
                        valid=np.array([True]*7 + [False]))
            groups = group_state(data, dict(ey=.3, vy=.4, tilt=5.))
            self.assertEqual(groups.tolist(), ["single_out", "single_in", "single_neutral",
                                                "multi_out", "multi_in", "multi_neutral",
                                                "track", "unknown"])

    def test_control_matches_number_on_each_route(self):
        rows = []
        for route, group, gain in [(1, "multi_out", .5), (1, "track", -.5), (2, "track", 1.)]:
            row = dict(route=route, group=group, environment=0)
            row.update({f"mse_{m}": 1. for m in MODELS})
            row["mse_22"] -= gain
            rows.append(row)
        _, result = model_tables(rows, dict.fromkeys(MODELS, 1.))
        alloc = next(x for x in result if x["model"] == 22)
        self.assertEqual(alloc["upgrades"], 1)
        self.assertAlmostEqual(alloc["targeted_mse"], 2.5/3)
        self.assertAlmostEqual(alloc["uniform_expected_mse"], 1.)


class PairTests(unittest.TestCase):
    def test_both_whole_orders_fail(self):
        # Long first misses short (3600 >= 3000). Waiting misses long (4400 >= 4000).
        p = compare_orders(800, 4000, 3000, 2400, 1300, 1100, 1200)
        self.assertTrue(p["split_only"])

    def test_waiting_can_be_enough(self):
        p = compare_orders(800, 5000, 3000, 2400, 1300, 1100, 1200)
        self.assertTrue(p["wait_ok"])
        self.assertFalse(p["split_only"])

    def test_tail_at_deadline_does_not_fit(self):
        p = compare_orders(800, 3600, 3000, 2400, 1300, 1100, 1200)
        self.assertFalse(p["split_ok"])
        self.assertFalse(p["split_only"])

    def test_no_free_preemption_outside_prefix(self):
        for t in (0, 1301):
            self.assertIsNone(compare_orders(t, 4000, 3000, 2400, 1300, 1100, 1200))

    def test_one_delivery_reserve_and_real_visibility(self):
        a = dict(vehicle="A", inferred_model=22, dpu_start_ns=1000000, tag=1,
                 dpu_api_start_ns=1010000, dpu_api_end_ns=3390000, cutoff_ns=10000000)
        b = dict(vehicle="B", inferred_model=19, dpu_start_ns=3420000, tag=2,
                 visible_ns=1800000, cutoff_ns=9000000, release_ms=0)
        cfg = {"case": dict(vehicles=["A","B"], gate_times=[[0,0,0],[0,0,.2]])}
        profiles = [(22, 4, "p50", 2400, 1300, 1100, 1200)]
        states = {1: "multi_in", 2: "multi_out"}
        p, = trace_rows("trial", [a,b], cfg, profiles, states)
        self.assertTrue(p["split_only"])
        self.assertEqual(p["peer_due_us"], 3000)
        self.assertEqual((p["long_group"], p["peer_group"]), ("multi_in", "multi_out"))
        b["visible_ns"] = 900000
        self.assertEqual(list(trace_rows("trial", [a,b], cfg, profiles, states)), [])
