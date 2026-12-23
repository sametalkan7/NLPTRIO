#!/usr/bin/env python3
"""Keep the Colab notebook's embedded scripts identical to repository sources."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = ROOT / "NLPTRIO_Colab.ipynb"
EMBEDDED_SCRIPTS = {
    "NLPTRIO_experiments.py": ROOT / "NLPTRIO_experiments.py",
    "NLPTRIO_build_submission.py": ROOT / "NLPTRIO_build_submission.py",
}


def expected_source(filename):
    script = EMBEDDED_SCRIPTS[filename].read_text(encoding="utf-8")
    return f"%%writefile {filename}\n{script}".splitlines(keepends=True)


def synchronize_notebook(notebook_path=DEFAULT_NOTEBOOK, write=True):
    notebook_path = Path(notebook_path)
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    changed = []

    for filename in EMBEDDED_SCRIPTS:
        marker = f"%%writefile {filename}"
        matching = [
            cell
            for cell in notebook.get("cells", [])
            if cell.get("cell_type") == "code"
            and cell.get("source")
            and cell["source"][0].rstrip("\n") == marker
        ]
        if len(matching) != 1:
            raise ValueError(
                f"Expected exactly one notebook cell starting with {marker!r}, "
                f"found {len(matching)}"
            )

        expected = expected_source(filename)
        if matching[0]["source"] != expected:
            matching[0]["source"] = expected
            changed.append(filename)

    if changed and write:
        notebook_path.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail when embedded scripts differ instead of updating the notebook.",
    )
    args = parser.parse_args()
    changed = synchronize_notebook(args.notebook, write=not args.check)
    if args.check and changed:
        parser.exit(
            1,
            "Notebook is out of sync for: "
            + ", ".join(changed)
            + ". Run python scripts/sync_colab.py.\n",
        )
    if changed:
        print("Synchronized:", ", ".join(changed))
    else:
        print("Notebook embedded scripts are synchronized.")


if __name__ == "__main__":
    main()
