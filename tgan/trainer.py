#!/usr/bin/env python

import logging
from typing import Optional, Dict, List
import os

import tensorflow as tf
import pandas as pd

logger = logging.getLogger(__name__)


class TGANTrainer:
    def __init__(self, model, strategy: Optional[tf.distribute.Strategy] = None,
                 mixed_precision: bool = False):
        self.model = model
        self.strategy = strategy or self._auto_detect_strategy()
        self.mixed_precision = mixed_precision

        if self.mixed_precision:
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            logger.info("Mixed precision training enabled")

        self._log_strategy()

    def _auto_detect_strategy(self) -> tf.distribute.Strategy:
        gpus = tf.config.list_physical_devices('GPU')

        if len(gpus) > 1:
            logger.info(f"Detected {len(gpus)} GPUs - using MirroredStrategy")
            return tf.distribute.MirroredStrategy()
        elif len(gpus) == 1:
            logger.info("Single GPU detected - using default strategy")
            return tf.distribute.get_strategy()
        else:
            logger.info("No GPU detected - using CPU")
            return tf.distribute.get_strategy()

    def _log_strategy(self):
        if isinstance(self.strategy, tf.distribute.MirroredStrategy):
            logger.info(f"Training strategy: MirroredStrategy (devices: {self.strategy.num_replicas_in_sync})")
        else:
            logger.info("Training strategy: Default (single device)")

    def train(self, data: pd.DataFrame, epochs: int = 300) -> Dict:
        logger.info(f"Starting training for {epochs} epochs")

        self.model.max_epoch = epochs
        self.model.fit(data)

        history_path = os.path.join(self.model.log_dir, 'history.json')
        if os.path.exists(history_path):
            import json
            with open(history_path, 'r') as f:
                history = json.load(f)
            return history

        return {}

    def evaluate(self, data: pd.DataFrame) -> Dict:
        if self.model.generator is None:
            raise ValueError("Train model first")

        logger.info(f"Evaluating on {len(data)} samples")

        samples_0 = self.model.sample(len(data) // 2, label=0)
        samples_1 = self.model.sample(len(data) // 2, label=1)

        return {
            'samples_label_0': samples_0,
            'samples_label_1': samples_1,
            'original_data': data
        }

    def save_checkpoint(self, path: str, force: bool = False):
        self.model.save(path, force=force)
        logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str) -> 'TGANModel':
        from tgan.model import TGANModel
        self.model = TGANModel.load(path)
        logger.info(f"Checkpoint loaded from {path}")
        return self.model


def create_trainer(model, use_mixed_precision: bool = False) -> TGANTrainer:
    logger.info("Creating trainer with auto-detected configuration")
    return TGANTrainer(model, mixed_precision=use_mixed_precision)
