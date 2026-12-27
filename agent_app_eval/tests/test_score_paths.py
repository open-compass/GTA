import json
from pathlib import Path
import tempfile
import unittest

from agent_app_eval.score_with_gpt52 import score_pack_incremental


class ScorePathTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pack = self.root / "pack.json"
        self.pack.write_text('{"tasks": [{"task_id": 1}]}', encoding="utf-8")
        self.details = self.root / "details.json"
        self.summary = self.root / "summary.json"

    def score(self, details, summary):
        return score_pack_incremental(
            pack_path=self.pack, out_path=details, summary_out=summary,
            proxy=None, dry_run=True, overwrite=True, force_resume=False, max_tasks=None,
        )

    def test_reject_aliases_before_writing(self):
        for details, summary in (
            (self.pack, self.summary),
            (self.details, self.pack),
            (self.details, self.root / "nested" / ".." / "details.json"),
        ):
            with self.subTest(details=details, summary=summary):
                before = self.pack.read_bytes()
                with self.assertRaisesRegex(ValueError, "distinct"):
                    self.score(details, summary)
                self.assertEqual(self.pack.read_bytes(), before)
                self.assertFalse(self.details.exists())
                self.assertFalse(self.summary.exists())

    def test_separate_outputs(self):
        self.score(self.details, self.summary)
        details = json.loads(self.details.read_text(encoding="utf-8"))
        summary = json.loads(self.summary.read_text(encoding="utf-8"))
        self.assertEqual(details["dry_run"]["n_tasks"], 1)
        self.assertEqual(summary["summary"]["n_total"], 1)
