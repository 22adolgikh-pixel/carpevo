import unittest

from cps.pipeline_gates import (
    filter_expert_rows,
    filter_queue_require_quad,
    filter_want_for_guest,
    has_confirmed_quad,
)


class TestPipelineGatesT052T019(unittest.TestCase):
    def test_require_quad_gate(self):
        rows_by_id = {
            "r_ok": {"id": "r_ok", "qs": "confirmed", "quad": [[0, 0], [1, 0], [1, 1], [0, 1]]},
            "r_noq": {"id": "r_noq", "qs": "auto", "quad": [[0, 0], [1, 0], [1, 1], [0, 1]]},
            "r_skip": {"id": "r_skip", "use": "skip", "qs": "confirmed", "quad": [[0, 0], [1, 0], [1, 1], [0, 1]]},
        }
        self.assertTrue(has_confirmed_quad(rows_by_id["r_ok"]))
        self.assertFalse(has_confirmed_quad(rows_by_id["r_noq"]))
        self.assertFalse(has_confirmed_quad(rows_by_id["r_skip"]))

        q = [{"rid": "r_ok"}, {"rid": "r_noq"}, {"rid": "r_skip"}]
        kept = filter_queue_require_quad(q, rows_by_id, "marks")
        self.assertEqual([x["rid"] for x in kept], ["r_ok"])

        # Non-element queues (e.g. frame) pass through untouched
        self.assertEqual(len(filter_queue_require_quad(q, rows_by_id, "frame")), 3)

    def test_guest_expert_filter(self):
        self.assertEqual(filter_want_for_guest(["frame", "quad", "ecl", "xfind", "sch"], is_guest=True), ["ecl", "sch"])
        rows = [
            {"id": "a", "frame": "whole"},
            {"id": "b", "frame": "not_rug"},
            {"id": "c", "frame": "whole"},
        ]
        kept = filter_expert_rows(rows, hidden_duplicates={"c"})
        self.assertEqual([r["id"] for r in kept], ["a"])


if __name__ == "__main__":
    unittest.main()
