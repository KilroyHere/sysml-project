from pathlib import Path
import csv
import importlib.util
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("w3_eval", ROOT / "src/w3/eval.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class EvaluationProfilesTest(unittest.TestCase):
    def test_published_scores_match_campaign_index(self):
        with (runner.ARTIFACTS / "w3-task-outcomes/index.csv").open(newline="") as stream:
            expected = {row["run"]: row for row in csv.DictReader(stream)}
        profiles = [p for p in runner.profiles().values() if p["run"]]
        self.assertCountEqual([p["run"] for p in profiles], expected.keys())
        for profile in profiles:
            with self.subTest(run=profile["run"]):
                row = expected[profile["run"]]
                score = runner.score(profile)
                for field, column in (("arrivals", "arrivals"), ("answered", "answered"),
                                      ("correct", "correct_final_sql")):
                    self.assertEqual(score[field], int(row[column]))

    def test_unmeasured_variant_cannot_inherit_evidence(self):
        variants = runner.profiles()
        self.assertIsNone(variants["qwen14-r8"]["run"])
        self.assertEqual(variants["qwen14-r8"]["model"], variants["qwen14"]["model"])
