import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_class


class TestClassificationProtocol(unittest.TestCase):
    def test_selection_uses_validation_f1_then_validation_auc_only(self):
        rows = [
            {
                "Classificador": "CatBoost",
                "Cenário": "30% Real (Baseline)",
                "% Sintético": "0%",
                "F1": 0.70,
                "AUC": 0.90,
                "F1 Validação": 0.60,
                "AUC Validação": 0.88,
            },
            {
                "Classificador": "CatBoost",
                "Cenário": "30% Real + 10% Sintético",
                "% Sintético": "10%",
                "F1": 0.99,
                "AUC": 0.99,
                "F1 Validação": 0.64,
                "AUC Validação": 0.90,
            },
            {
                "Classificador": "CatBoost",
                "Cenário": "30% Real + 20% Sintético",
                "% Sintético": "20%",
                "F1": 0.40,
                "AUC": 0.70,
                "F1 Validação": 0.66,
                "AUC Validação": 0.89,
            },
            {
                "Classificador": "CatBoost",
                "Cenário": "30% Real + 30% Sintético",
                "% Sintético": "30%",
                "F1": 0.20,
                "AUC": 0.60,
                "F1 Validação": 0.66,
                "AUC Validação": 0.91,
            },
            {
                "Classificador": "CatBoost",
                "Cenário": "0% Real + 100% Sintético",
                "% Sintético": "100%",
                "F1": 0.50,
                "AUC": 0.80,
                "F1 Validação": 0.55,
                "AUC Validação": 0.82,
            },
        ]

        selected = test_class.select_final_rows(pd.DataFrame(rows))

        self.assertEqual(
            selected["Semi-Sintético"]["Cenário"],
            "30% Real + 30% Sintético",
        )

    def test_selection_prefers_smaller_ratio_after_validation_tie(self):
        frame = pd.DataFrame([
            {
                "Classificador": "CatBoost",
                "Cenário": "20% Real (Baseline)",
                "% Sintético": "0%",
                "F1 Validação": 0.60,
                "AUC Validação": 0.90,
            },
            {
                "Classificador": "CatBoost",
                "Cenário": "20% Real + 10% Sintético",
                "% Sintético": "10%",
                "F1 Validação": 0.65,
                "AUC Validação": 0.91,
            },
            {
                "Classificador": "CatBoost",
                "Cenário": "20% Real + 20% Sintético",
                "% Sintético": "20%",
                "F1 Validação": 0.65,
                "AUC Validação": 0.91,
            },
            {
                "Classificador": "CatBoost",
                "Cenário": "0% Real + 100% Sintético",
                "% Sintético": "100%",
                "F1 Validação": 0.50,
                "AUC Validação": 0.80,
            },
        ])

        selected = test_class.select_final_rows(frame)

        self.assertEqual(
            selected["Semi-Sintético"]["Cenário"],
            "20% Real + 10% Sintético",
        )

    def test_stratified_mixtures_are_class_controlled_and_nested(self):
        X_real = pd.DataFrame({"id": np.arange(-8, 0)})
        y_real = pd.Series([0, 0, 0, 0, 0, 0, 1, 1])
        X_synth = pd.DataFrame({"id": np.arange(100, 120)})
        y_synth = pd.Series([0] * 15 + [1] * 5)

        X_50, y_50 = test_class.create_stratified_mixture(
            X_real, y_real, X_synth, y_synth, 50, random_seed=7
        )
        X_100, y_100 = test_class.create_stratified_mixture(
            X_real, y_real, X_synth, y_synth, 100, random_seed=7
        )

        synth_50 = X_50.loc[X_50["id"] >= 100, "id"]
        synth_100 = X_100.loc[X_100["id"] >= 100, "id"]
        synth_50_targets = y_50.loc[X_50["id"] >= 100]

        self.assertEqual(len(synth_50), 4)
        self.assertEqual(synth_50_targets.value_counts().to_dict(), {0: 3, 1: 1})
        self.assertTrue(set(synth_50).issubset(set(synth_100)))

    def test_single_run_standard_deviation_is_not_reported_as_zero(self):
        run = {
            "auc": 0.9,
            "validation_auc": 0.88,
            "f1": 0.7,
            "validation_f1": 0.65,
            "robust_validation_f1": 0.6,
            "accuracy": 0.8,
            "precision": 0.7,
            "recall": 0.7,
            "threshold": 0.4,
        }

        aggregated = test_class.aggregate_metrics([run])

        self.assertTrue(np.isnan(aggregated["f1_std"]))
        self.assertTrue(np.isnan(aggregated["auc_std"]))

    def test_prepare_data_rejects_schema_mismatch(self):
        train = pd.DataFrame({
            "x": [0.0, 1.0, 2.0],
            test_class.LABEL_COLUMN: [0, 1, -1],
        })
        validation = pd.DataFrame({
            "x": [0.0, 1.0],
            test_class.LABEL_COLUMN: [0, 1],
        })
        test = validation.copy()
        synthetic = pd.DataFrame({
            "different": [0.0, 1.0],
            test_class.LABEL_COLUMN: [0, 1],
        })

        with self.assertRaisesRegex(ValueError, "Schema incompatível"):
            test_class.prepare_data(
                train, validation, test, synthetic, test_class.LABEL_COLUMN
            )


    def test_paired_statistics_detect_consistent_gain(self):
        statistics = test_class.paired_mean_statistics(
            np.full(10, 0.05)
        )

        self.assertAlmostEqual(
            statistics["mean_difference"], 0.05
        )
        self.assertGreater(statistics["ci95_low"], 0.0)
        self.assertLess(
            statistics["permutation_p_value"], 0.01
        )

    def test_run_single_experiment_saves_run_and_prediction_artifacts(self):
        label = test_class.LABEL_COLUMN
        train = pd.DataFrame({
            "x": np.arange(1, 7, dtype=float),
            label: [0, 1, -1, 0, 1, -1],
        })
        validation = pd.DataFrame({
            "x": np.arange(101, 105, dtype=float),
            label: [0, 1, 0, 1],
        })
        test = pd.DataFrame({
            "x": np.arange(201, 205, dtype=float),
            label: [0, 1, 0, 1],
        })
        synthetic = pd.DataFrame({
            "x": np.arange(301, 321, dtype=float),
            label: [0, 1] * 10,
        })

        def fake_classifiers(
            classifier_suite="dummy", random_seed=42
        ):
            del classifier_suite, random_seed
            return {"Dummy": object()}

        def fake_evaluator(
            clf,
            X_train,
            y_train,
            X_unlabeled,
            X_validation,
            y_validation,
            X_test,
            y_test,
            **kwargs,
        ):
            del (
                clf,
                X_train,
                y_train,
                X_unlabeled,
                kwargs,
            )
            validation_probabilities = np.linspace(
                0.2, 0.8, len(X_validation)
            )
            test_probabilities = np.linspace(
                0.2, 0.8, len(X_test)
            )
            return {
                "auc": 0.8,
                "validation_auc": 0.8,
                "brier": 0.2,
                "validation_brier": 0.2,
                "f1": 0.7,
                "validation_f1": 0.7,
                "robust_validation_f1": 0.6,
                "accuracy": 0.75,
                "precision": 0.7,
                "recall": 0.7,
                "threshold": 0.5,
                "epochs_trained": 20,
                "training_categorical_missing": 0,
                "validation_probabilities": (
                    validation_probabilities
                ),
                "validation_targets": np.asarray(
                    y_validation, dtype=np.int32
                ),
                "test_probabilities": test_probabilities,
                "test_targets": np.asarray(
                    y_test, dtype=np.int32
                ),
            }

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(
                    test_class,
                    "get_classifiers",
                    side_effect=fake_classifiers,
                ),
                patch.object(
                    test_class,
                    "evaluate_classifier_with_self_training",
                    side_effect=fake_evaluator,
                ),
            ):
                result = test_class.run_single_experiment(
                    train,
                    validation,
                    test,
                    synthetic,
                    Path(directory),
                    label_pct=20,
                    source_name="pseudo_labeling",
                    classifier_suite="dummy",
                    repetitions=1,
                    base_seed=42,
                )

            runs = pd.read_csv(
                Path(directory)
                / "resultados_execucoes_20.csv"
            )
            predictions = pd.read_csv(
                Path(directory) / "predicoes_20.csv"
            )

        self.assertIn("Brier", result.columns)
        self.assertEqual(len(runs), 12)
        self.assertEqual(len(predictions), 12 * 8)
        self.assertEqual(set(predictions["Split"]), {
            "validação", "teste"
        })

if __name__ == "__main__":
    unittest.main()
