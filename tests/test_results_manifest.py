import tempfile
import unittest
from pathlib import Path

from scripts.results_manifest import update_manifest, verify_manifest


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "nlptrio_results"


class ResultsManifestTests(unittest.TestCase):
    def test_committed_result_manifest_is_current(self):
        self.assertEqual(verify_manifest(RESULTS), [])

    def test_verifier_reports_changed_missing_and_new_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            first = results / "first.json"
            second = results / "second.csv"
            ignored = results / "notes.txt"
            first.write_text('{"value": 1}\n', encoding="utf-8")
            second.write_text("label\n1\n", encoding="utf-8")
            ignored.write_text("not a measured artifact", encoding="utf-8")
            update_manifest(results)

            self.assertEqual(verify_manifest(results), [])

            first.write_text('{"value": 2}\n', encoding="utf-8")
            second.unlink()
            (results / "new.json").write_text("{}\n", encoding="utf-8")
            issues = verify_manifest(results)

            self.assertIn("checksum mismatch: first.json", issues)
            self.assertIn("missing artifact: second.csv", issues)
            self.assertIn("unrecorded artifact: new.json", issues)
            self.assertFalse(any("notes.txt" in issue for issue in issues))


if __name__ == "__main__":
    unittest.main()
