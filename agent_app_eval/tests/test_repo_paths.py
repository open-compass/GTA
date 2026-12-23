import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


APP = Path(__file__).resolve().parents[1]


class RepositoryPathTests(unittest.TestCase):
    def test_dry_run_resolves_repo_relative_attachments_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pack = folder / "pack.json"
            out = folder / "details.json"
            attachments = [
                "agent_app_eval/README.md",
                str(pack),
                f"{APP.parent.name}/agent_app_eval/README.md",
            ]
            pack.write_text(json.dumps({
                "tasks": [{"task_id": 7, "attached_files": attachments}],
            }), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(APP / "score_with_gpt52.py"), "--dry-run",
                 "--in-pack", str(pack), "--out", str(out)],
                check=True, cwd=folder, capture_output=True,
            )
            report = json.loads(out.read_text(encoding="utf-8"))["dry_run"]
            self.assertEqual(report, {"n_tasks": 1, "missing_attached_files": []})

    def test_runner_emits_paths_relative_to_the_checkout(self):
        code = (
            "import run_agents as runner; "
            "from pathlib import Path; "
            "print(runner._relpath_from_repo(Path('README.md').resolve()))"
        )
        path = subprocess.check_output([sys.executable, "-c", code], cwd=APP, text=True)
        self.assertEqual(Path(path.strip()), Path("agent_app_eval/README.md"))
