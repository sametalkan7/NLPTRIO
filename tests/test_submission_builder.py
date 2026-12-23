import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pptx import Presentation
from pptx.util import Inches

from NLPTRIO_build_submission import REPOSITORY_URL, make


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "nlptrio_results"


def presentation_text(presentation):
    return "\n".join(
        shape.text
        for slide in presentation.slides
        for shape in slide.shapes
        if hasattr(shape, "text_frame")
    )


class SubmissionBuilderTests(unittest.TestCase):
    def test_builds_complete_deck_from_measured_results(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "submission.pptx"
            make(
                SimpleNamespace(
                    results=str(RESULTS), output=str(output), skip_pdf=True
                )
            )

            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 50_000)
            deck = Presentation(output)
            text = presentation_text(deck)

        self.assertEqual(len(deck.slides), 14)
        self.assertEqual(deck.slide_width, Inches(13.333))
        self.assertEqual(deck.slide_height, Inches(7.5))
        for required in (
            REPOSITORY_URL,
            "0.4087",
            "970",
            "0.6658",
            "complete the fixed 5-fold × 3-seed BERTurk A/B comparison",
        ):
            with self.subTest(required=required):
                self.assertIn(required, text)

        for forbidden in (
            "NOT DECIDED YET",
            "METHOD RESULTS, INTERVAL AND MAIN ERROR FINDING TO BE INSERTED",
            "Next decision: run the fixed baseline",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, text)

    def test_rejects_noncanonical_result_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results"
            results.mkdir()
            (results / "baseline_summary.json").write_text(
                json.dumps({"tfidf_logreg": {"pooled_out_of_fold_macro_f1": 1.0}}),
                encoding="utf-8",
            )
            (results / "audit.json").write_text(
                json.dumps({"total_rows": 10, "num_pets": 2}), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "real 2,436-row / 70-PET"):
                make(
                    SimpleNamespace(
                        results=str(results),
                        output=str(Path(directory) / "invalid.pptx"),
                        skip_pdf=True,
                    )
                )


if __name__ == "__main__":
    unittest.main()
