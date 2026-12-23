import json
import tempfile
import unittest
from pathlib import Path

from scripts.sync_colab import (
    DEFAULT_NOTEBOOK,
    EMBEDDED_SCRIPTS,
    expected_source,
    synchronize_notebook,
)


class NotebookSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(DEFAULT_NOTEBOOK.read_text(encoding="utf-8"))

    def test_notebook_is_valid_and_output_free(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertGreaterEqual(self.notebook["nbformat_minor"], 5)
        self.assertEqual(len(self.notebook["cells"]), 16)
        code_cells = [
            cell for cell in self.notebook["cells"] if cell["cell_type"] == "code"
        ]
        self.assertEqual(len(code_cells), 9)
        for cell in code_cells:
            self.assertEqual(cell.get("outputs", []), [])
            self.assertIsNone(cell.get("execution_count"))

    def test_embedded_scripts_match_repository_sources(self):
        for filename in EMBEDDED_SCRIPTS:
            marker = f"%%writefile {filename}"
            matching = [
                cell
                for cell in self.notebook["cells"]
                if cell["cell_type"] == "code"
                and cell.get("source")
                and cell["source"][0].rstrip("\n") == marker
            ]
            with self.subTest(filename=filename):
                self.assertEqual(len(matching), 1)
                self.assertEqual(matching[0]["source"], expected_source(filename))

    def test_sync_repairs_a_stale_notebook_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / "copy.ipynb"
            notebook = json.loads(DEFAULT_NOTEBOOK.read_text(encoding="utf-8"))
            target = next(
                cell
                for cell in notebook["cells"]
                if cell["cell_type"] == "code"
                and cell.get("source")
                and cell["source"][0].startswith("%%writefile NLPTRIO_experiments.py")
            )
            target["source"] = target["source"][:2]
            copy.write_text(
                json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8",
            )

            changed = synchronize_notebook(copy)
            self.assertEqual(changed, ["NLPTRIO_experiments.py"])
            self.assertEqual(synchronize_notebook(copy), [])


if __name__ == "__main__":
    unittest.main()
