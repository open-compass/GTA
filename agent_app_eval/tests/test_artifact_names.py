import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agent_app_eval import run_agents


class ArtifactNamesTest(unittest.TestCase):
    def test_distinct_outputs_keep_their_contents(self):
        self.check_downloads(client=None)
        client = Mock()
        client.files.content.side_effect = lambda file_id: file_id.encode()
        self.check_downloads(client=client)

    def check_downloads(self, client):
        backend = Mock(task_mode=None, agent_profile="test", openai_client=client)
        backend._create_task_with_retry.return_value = {
            "output": "done",
            "files": [
                {"fileUrl": "first", "fileName": "报告.txt"},
                {"fileUrl": "second", "fileName": "结果.txt"},
                {"type": "output_file", "file_id": "third", "filename": "report.txt"},
                {"type": "output_file", "file_id": "fourth", "filename": "report.txt"},
            ],
        }

        def save(value, path, **kwargs):
            path.write_text(value)

        backend._download_file_id.side_effect = save
        task = run_agents.TaskInput(task_id=1, prompt="test", full_tree={}, resources=[])
        with tempfile.TemporaryDirectory() as tmp, patch.object(run_agents, "_download_url", save):
            root = Path(tmp)
            folder = root / "task_1"
            folder.mkdir()
            existing = folder / "report.txt"
            existing.write_text("previous")
            result = run_agents.ManusBackend.run_one(backend, task, root, dry_run=False, debug=False)
            paths = [Path(p) for p in result["attached_files"]]
            self.assertCountEqual([p.read_text() for p in paths], ["first", "second", "third", "fourth"])
            self.assertTrue(all(p.suffix == ".txt" for p in paths))
            self.assertEqual(existing.read_text(), "previous")
