import unittest

import numpy as np

from tgan.model import TGANModel


class FlexMatchStateTests(unittest.TestCase):
    def make_model(self, **overrides):
        config = {
            "continuous_columns": [],
            "label_column": "label",
            "save_checkpoints": False,
            "save_diagnostics": False,
            "batch_size": 2,
            "semi_supervised_method": "flexmatch",
            "flexmatch_base_threshold": 0.95,
            "flexmatch_warmup_epochs": 5,
            "flexmatch_min_threshold_scale": 0.5,
        }
        config.update(overrides)
        return TGANModel(**config)

    def test_flexmatch_initializes_curriculum_state(self):
        model = self.make_model()
        model._initialize_flexmatch_state()

        self.assertEqual(model.semi_supervised_method, "flexmatch")
        np.testing.assert_allclose(
            model._flexmatch_class_counts.numpy(),
            np.array([0.0, 0.0], dtype=np.float32),
        )
        np.testing.assert_allclose(
            model._flexmatch_last_thresholds.numpy(),
            np.array([0.95, 0.95], dtype=np.float32),
        )
        self.assertEqual(int(model._flexmatch_epoch.numpy()), 0)


if __name__ == "__main__":
    unittest.main()
