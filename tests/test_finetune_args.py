import subprocess
import sys
import unittest
from pathlib import Path


class FinetuneArgumentTests(unittest.TestCase):
    def test_help_resolves_all_training_arguments(self):
        script = Path(__file__).resolve().parents[1] / "finetune" / "finetune.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ("--use_lora", "--train_data_file", "--lr_scheduler_type"):
            self.assertIn(option, result.stdout)
