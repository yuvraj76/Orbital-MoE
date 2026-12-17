"""Integrity boundaries and comparisons used by the quick start."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))
import check_replay
import reproduce_paper


class PaperWorkflow(unittest.TestCase):
    def test_new_external_outputs(self):
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as work:
            folder = Path(work)
            (folder / "alias").symlink_to(ROOT, target_is_directory=True)
            for bad in (ROOT, ROOT.parent, ROOT / "results", folder, folder / "alias",
                        folder / "alias" / "results"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    reproduce_paper.destination(bad)
            self.assertEqual(reproduce_paper.destination(folder / "result"), folder / "result")

    def test_prefixes_complete_before_next_arrival(self):
        for profile in check_replay.CASES:
            tasks, groups, n = check_replay.references(profile)
            self.assertEqual(len(tasks), 6)
            for task in tasks:
                tid = task["id"]
                group = groups[tid]
                fields = check_replay.FIELDS
                rows = [{k: group[i][k] for k in fields} for i in range(n)]
                check_replay.compare(rows, group, n, tid)
                for field, value in (("stages_completed", "0"), ("latency_s", "nan"),
                                     ("status", "failed"), ("home_provider", "9"),
                                     ("completion_s", str(float(rows[0]["completion_s"]) + .0001))):
                    with self.subTest(profile=profile, tid=tid, field=field), self.assertRaises(ValueError):
                        check_replay.compare([{**rows[0], field: value}, *rows[1:]], group, n, tid)
                with self.assertRaises(ValueError):
                    check_replay.compare(rows[1:], group, n, tid)


if __name__ == "__main__":
    unittest.main()
