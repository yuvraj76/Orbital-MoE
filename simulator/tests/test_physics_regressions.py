"""Run the scheduler arithmetic suite in an isolated interpreter."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class IndependentPhysics(unittest.TestCase):
    def test_scheduler_and_finite_configuration_regressions(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            command = [sys.executable, "-B", str(ROOT / "audit/physics/test_scheduler.py"),
                       "--report", str(out / "physics.json")]
            result = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode, 0, result.stdout)
            receipt = json.loads((out / "physics.json").read_text())
            self.assertEqual(receipt["status"], "PASSED")
            self.assertEqual(receipt["actual_simulations"], 77)
            self.assertEqual(receipt["test_methods"], 14)
            config = subprocess.run([sys.executable, "-B", str(ROOT / "audit/test_finite_horizons.py")],
                                    env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(config.returncode, 0, config.stdout)


if __name__ == "__main__":
    unittest.main()
