import unittest

import numpy as np
import tensorflow as tf

from tgan.model import TGANModel


class C3MatchTests(unittest.TestCase):
    def make_model(self, **overrides):
        config = {
            "continuous_columns": [],
            "label_column": "label",
            "save_checkpoints": False,
            "save_diagnostics": False,
            "batch_size": 4,
            "semi_supervised_method": "c3_match",
        }
        config.update(overrides)
        return TGANModel(**config)

    def test_constructor_preserves_c3_configuration(self):
        model = self.make_model(
            c3_teacher_blend=0.65,
            c3_auc_weight=0.5,
            c3_mmd_weight=2.0,
        )

        self.assertEqual(model.semi_supervised_method, "c3_match")
        self.assertAlmostEqual(model.c3_teacher_blend, 0.65)
        self.assertAlmostEqual(model.c3_auc_weight, 0.5)
        self.assertAlmostEqual(model.c3_mmd_weight, 2.0)

    def test_soft_f1_rewards_correct_probabilities(self):
        targets = tf.constant([0.0, 0.0, 1.0, 1.0])
        correct = tf.constant([0.05, 0.10, 0.90, 0.95])
        incorrect = 1.0 - correct

        correct_loss = float(TGANModel._c3_soft_f1_loss(targets, correct))
        incorrect_loss = float(TGANModel._c3_soft_f1_loss(targets, incorrect))

        self.assertLess(correct_loss, incorrect_loss)

    def test_pairwise_auc_rewards_correct_ranking(self):
        targets = tf.constant([0.0, 0.0, 1.0, 1.0])
        correct_scores = tf.constant([-2.0, -1.0, 1.0, 2.0])
        reversed_scores = -correct_scores

        correct_loss = float(
            TGANModel._c3_pairwise_auc_loss(targets, correct_scores)
        )
        reversed_loss = float(
            TGANModel._c3_pairwise_auc_loss(targets, reversed_scores)
        )

        self.assertLess(correct_loss, reversed_loss)

    def test_mmd_detects_distribution_shift(self):
        reference = tf.constant(
            [[0.0, 0.0], [0.2, 0.1], [0.4, 0.3]], dtype=tf.float32
        )
        identical = float(TGANModel._c3_rbf_mmd(reference, reference))
        shifted = float(TGANModel._c3_rbf_mmd(reference, reference + 2.0))

        self.assertLess(identical, 1e-6)
        self.assertGreater(shifted, identical + 0.1)

    def test_soft_labels_build_conditional_targets(self):
        model = self.make_model(c3_reference_size=8)
        labeled_data = np.array(
            [[0.0, 0.0], [0.1, 0.2], [0.8, 0.9], [1.0, 0.8]],
            dtype=np.float32,
        )
        labels = np.array([0, 0, 1, 1], dtype=np.int32)
        unlabeled_data = np.array(
            [[0.2, 0.1], [0.9, 1.0]], dtype=np.float32
        )
        probabilities = np.array(
            [[0.90, 0.10], [0.05, 0.95]], dtype=np.float32
        )
        model._c3_tabular_teacher_probs = tf.constant(probabilities)
        model._real_feature_marginals_per_class = {}

        model._initialize_c3_distribution_targets(
            labeled_data, labels, unlabeled_data
        )

        self.assertEqual(
            tuple(model._real_feature_marginals_per_class[0].shape), (1, 2)
        )
        self.assertEqual(
            tuple(model._real_feature_marginals_per_class[1].shape), (1, 2)
        )
        self.assertGreaterEqual(len(model._c3_class_references[0]), 2)
        self.assertGreaterEqual(len(model._c3_class_references[1]), 2)
        self.assertTrue(np.isfinite(model._real_feature_label_corr.numpy()).all())

    def test_type_aware_augmentation_keeps_probability_blocks_valid(self):
        model = self.make_model()
        model.metadata = {
            "details": [
                {"type": "category", "n": 2},
                {"type": "value", "n": 2},
            ]
        }
        data = tf.constant(
            [
                [1.0, 0.0, -0.5, 0.8, 0.2],
                [0.0, 1.0, 0.5, 0.1, 0.9],
                [1.0, 0.0, 0.2, 0.6, 0.4],
                [0.0, 1.0, -0.2, 0.3, 0.7],
            ],
            dtype=tf.float32,
        )

        augmented = model._apply_c3_tabular_augmentation(data, strength=1.5)

        self.assertEqual(tuple(augmented.shape), tuple(data.shape))
        np.testing.assert_allclose(
            tf.reduce_sum(augmented[:, :2], axis=1).numpy(), 1.0, atol=1e-6
        )
        np.testing.assert_allclose(
            tf.reduce_sum(augmented[:, 3:5], axis=1).numpy(), 1.0, atol=1e-6
        )


    def test_fixed_step_budget_repeats_full_labeled_batches(self):
        model = self.make_model(batch_size=4, c3_fixed_step_budget=True)
        data = np.arange(12, dtype=np.float32).reshape(6, 2)
        labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)

        batches = list(
            model._build_labeled_training_dataset(data, labels)
            .take(3)
            .as_numpy_iterator()
        )

        self.assertEqual(len(batches), 3)
        self.assertTrue(all(batch_data.shape == (4, 2) for batch_data, _ in batches))

    def test_historical_c3_dataset_remains_finite(self):
        model = self.make_model(batch_size=4, c3_fixed_step_budget=False)
        data = np.arange(12, dtype=np.float32).reshape(6, 2)
        labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)

        batches = list(
            model._build_labeled_training_dataset(data, labels).as_numpy_iterator()
        )

        self.assertEqual([batch_data.shape[0] for batch_data, _ in batches], [4, 2])

    def test_adaptive_step_budget_ratio_is_preserved_and_clipped(self):
        half_budget = self.make_model(c3_step_budget_ratio=0.5)
        oversized_budget = self.make_model(c3_step_budget_ratio=2.0)
        undersized_budget = self.make_model(c3_step_budget_ratio=0.01)

        self.assertAlmostEqual(half_budget.c3_step_budget_ratio, 0.5)
        self.assertAlmostEqual(oversized_budget.c3_step_budget_ratio, 1.0)
        self.assertAlmostEqual(undersized_budget.c3_step_budget_ratio, 0.1)


if __name__ == "__main__":
    unittest.main()
