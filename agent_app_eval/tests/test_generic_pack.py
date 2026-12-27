import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "examples/build_eval_pack_from_agent_app_result.py"


class GenericPackTest(unittest.TestCase):
    def build(self, dataset):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "end.json").write_text(json.dumps(dataset), encoding="utf-8")
            (root / "ids.txt").write_text("7\n2\n", encoding="utf-8")
            for task in (7, 2):
                folder = root / str(task)
                folder.mkdir()
                (folder / "final.txt").write_text(f"answer {task}", encoding="utf-8")
            subprocess.run([
                sys.executable, str(SCRIPT), "--dataset-end-json", str(root / "end.json"),
                "--task-ids", str(root / "ids.txt"), "--result-dir", str(root),
                "--out-pack", str(root / "pack.json"),
            ], check=True)
            return json.loads((root / "pack.json").read_text(encoding="utf-8"))["tasks"]

    def test_workflow_mapping_in_selection_order(self):
        dataset = {
            str(i): {"dialogs": [{"content": f"question {i}"}], "sub_tasks": [{"id": i}]}
            for i in (2, 7)
        }
        rows = self.build(dataset)
        self.assertEqual([row["task_id"] for row in rows], [7, 2])
        self.assertEqual(rows[0]["origin_prompt"], ["question 7"])
        self.assertEqual(rows[0]["full_tree"], [{"id": 7}])
        self.assertEqual(rows[1]["assistant_outputs"][0][0]["content"], "answer 2")

    def test_existing_list_formats(self):
        rows = [{"task_id": 2, "query": "q"}, {"task_id": "7", "prompt": "p", "full_tree": [7]}]
        for dataset in (rows, {"tasks": rows}):
            tasks = self.build(dataset)
            self.assertEqual([item["origin_prompt"] for item in tasks], [["p"], ["q"]])
            self.assertEqual(tasks[0]["full_tree"], [7])
