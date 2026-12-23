import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


APP = Path(__file__).resolve().parents[1]


class TaskIdTests(unittest.TestCase):
    def test_duplicate_pack_ids_do_not_replace_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack = root / "pack.json"
            out = root / "details.json"
            summary = root / "summary.json"
            out.write_text("previous details", encoding="utf-8")
            summary.write_text("previous summary", encoding="utf-8")
            for duplicate in (7, "007"):
                with self.subTest(duplicate=duplicate):
                    pack.write_text(json.dumps({"tasks": [
                        {"task_id": 7, "attached_files": ["missing.txt"]},
                        {"task_id": duplicate, "attached_files": []},
                    ]}), encoding="utf-8")
                    result = subprocess.run(
                        [sys.executable, str(APP / "score_with_gpt52.py"),
                         "--in-pack", str(pack), "--out", str(out), "--summary-out",
                         str(summary), "--dry-run", "--overwrite"],
                        capture_output=True, text=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Duplicate task_id: 7", result.stderr)
                    self.assertEqual(out.read_text(encoding="utf-8"), "previous details")
                    self.assertEqual(summary.read_text(encoding="utf-8"), "previous summary")

    def test_duplicate_task_list_fails_before_loading_the_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = root / "ids.txt"
            ids.write_text("7\n\n007\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(APP / "run_agents.py"), "--backend", "manus",
                 "--task-ids", str(ids), "--dataset-end-json", str(root / "missing.json"),
                 "--dry-run"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Duplicate task_id: 7", result.stderr)
