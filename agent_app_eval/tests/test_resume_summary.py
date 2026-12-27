import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_app_eval import score_with_gpt52 as scoring


class ResumeSummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.pack = root / "pack.json"
        self.pack.write_text('{"tasks": [{"task_id": 1}]}', encoding="utf-8")
        self.details = root / "details.json"
        self.summary = root / "summary.json"

    def score(self, max_tasks=None):
        with patch.object(scoring, "_ensure_openai_api_key", side_effect=AssertionError), \
                patch.object(scoring, "_load_evaluator_class", side_effect=AssertionError):
            scoring.score_pack_incremental(
                pack_path=self.pack, out_path=self.details, summary_out=self.summary,
                proxy=None, dry_run=False, overwrite=False, force_resume=False, max_tasks=max_tasks,
            )
        return json.loads(self.summary.read_text(encoding="utf-8"))["summary"]

    def test_rebuild_missing_summary_for_finished_pack(self):
        state = {"task_results": {"1": {"status": "ok", "score": 0.75}}}
        self.details.write_text(json.dumps(state), encoding="utf-8")
        before = self.details.read_bytes()
        summary = self.score()
        self.assertEqual(summary["n_ok"], 1)
        self.assertEqual(summary["mean_ok_score"], 0.75)
        self.assertEqual(self.details.read_bytes(), before)

    def test_zero_budget_writes_pending_outputs(self):
        summary = self.score(max_tasks=0)
        self.assertEqual(summary["n_done"], 0)
        self.assertEqual(summary["n_total"], 1)
        self.assertEqual(json.loads(self.details.read_text(encoding="utf-8"))["task_results"], {})
