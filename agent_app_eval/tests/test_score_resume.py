import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agent_app_eval import score_with_gpt52 as scorer


class ScoreResumeTest(unittest.TestCase):
    def test_resume_retries_only_failed_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = root / "pack.json"
            details = root / "details.json"
            summary = root / "summary.json"
            pack.write_text(json.dumps({"tasks": [{"task_id": i} for i in range(4)]}))
            options = dict(
                pack_path=pack, out_path=details, summary_out=summary, proxy=None,
                dry_run=False, overwrite=False, force_resume=False, max_tasks=None,
            )
            evaluator = Mock()
            evaluator.score.side_effect = [
                {"sample_scores": [0]}, {"sample_scores": [float("nan")]},
                {"gpt_score": "bad"}, {}, {"gpt_score": 1},
                {"sample_scores": [0.5]}, {"gpt_score": "0.5"},
            ]
            with patch.object(scorer, "_ensure_openai_api_key"), patch.object(
                scorer, "_maybe_fix_env_base_url"
            ), patch.object(scorer, "_load_evaluator_class", return_value=Mock(return_value=evaluator)):
                scorer.score_pack_incremental(**options)
                first = json.loads(summary.read_text())["summary"]
                self.assertEqual((first["n_ok"], first["n_error"]), (1, 3))
                self.assertEqual(first["mean_ok_score"], 0)
                # A legacy run may already have marked an invalid score as ok.
                legacy = json.loads(details.read_text())
                legacy["task_results"]["1"].update(status="ok", score=None)
                details.write_text(json.dumps(legacy))
                state = scorer.score_pack_incremental(**options)

            self.assertEqual(evaluator.score.call_count, 7)
            self.assertEqual(state["task_results"]["0"]["attempt"], 1)
            final = json.loads(summary.read_text())["summary"]
            self.assertEqual((final["n_ok"], final["mean_ok_score"]), (4, 0.5))

    def test_legacy_ok_records_require_a_finite_score(self):
        state = {"task_results": {
            str(i): {"status": "ok", "score": value}
            for i, value in enumerate([0.5, None, True, "inf", float("-inf")])
        }}
        report = scorer._compute_summary(list(range(5)), state)
        self.assertEqual(report["summary"]["n_ok"], 1)
        self.assertEqual(report["summary"]["mean_ok_score"], 0.5)
        json.dumps(report, allow_nan=False)
