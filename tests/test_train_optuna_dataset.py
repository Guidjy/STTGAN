import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_optuna


class TrainOptunaDatasetConfigTest(unittest.TestCase):
    def test_basic_loop_runs_only_three_methods_from_10_to_100(self):
        args = argparse.Namespace(
            audit_candidate=False,
            basic=True,
            isolated_scenario=False,
            method=None,
            label_pct=None,
            start_method="c3_match",
            start_label_pct=100,
            run_method=None,
            run_label_pct=None,
        )
        calls = []

        def record_scenario(method, percentage):
            calls.append((method, percentage))
            return {"method": method, "labeled_percentage": percentage}

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_root = Path(temporary_directory)
            with (
                patch.object(train_optuna, "parse_args", return_value=args),
                patch.object(
                    train_optuna,
                    "run_isolated_scenario",
                    side_effect=record_scenario,
                ),
                patch.object(train_optuna, "OPTUNA_ROOT", temporary_root),
            ):
                self.assertEqual(train_optuna.main(), 0)

            summary = json.loads(
                (temporary_root / "batch_summary.json").read_text(encoding="utf-8")
            )

        expected = [
            (method, percentage)
            for method in train_optuna.BASIC_METHODS
            for percentage in range(10, 101, 10)
        ]
        self.assertEqual(calls, expected)
        self.assertEqual(len(summary), 30)
        self.assertEqual(
            {item["method"] for item in summary},
            {"pseudo_labeling", "fixmatch", "flexmatch"},
        )


if __name__ == "__main__":
    unittest.main()
