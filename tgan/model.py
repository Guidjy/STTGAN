#!/usr/bin/env python

import json
import os
import logging
import threading
import pickle
from typing import Optional, List, Dict, Tuple, Callable
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.saving import register_keras_serializable

tf_version = tuple(map(int, tf.__version__.split('.')[:2]))
if int(tf.__version__.split('.')[1]) < 15:
    raise RuntimeError(f"TensorFlow 2.15+ required, got {tf.__version__}")

gpus = tf.config.list_physical_devices('GPU')
cpus = tf.config.list_physical_devices('CPU')
print(f"\n{'='*60}")
print(f" DEVICE CONFIGURATION")
print(f"{'='*60}")
print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU disponíveis: {len(gpus)}")
if gpus:
    for i, gpu in enumerate(gpus):
        print(f"  GPU {i}: {gpu.name}")
    print(f"✅ Usando GPU para treinamento")
else:
    print(f"✅ Usando CPU para treinamento")
print(f"CPU disponível: {len(cpus)}")
print(f"{'='*60}\n")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_deserialization_metadata = None


def _set_deserialization_metadata(metadata: Dict) -> None:
    global _deserialization_metadata
    _deserialization_metadata = metadata


def _get_deserialization_metadata() -> Optional[Dict]:
    global _deserialization_metadata
    return _deserialization_metadata


def _clear_deserialization_metadata() -> None:
    global _deserialization_metadata
    _deserialization_metadata = None


try:
    from tgan.data import LabelAwarePreprocessor
    HAS_TGAN = True
except ImportError:
    HAS_TGAN = False
    logger.warning("tgan.data not available - limited preprocessing capabilities")

TUNABLE_VARIABLES = {
    'batch_size': [50, 100, 200],
    'z_dim': [50, 100, 200, 400],
    'num_gen_feature': [100, 200, 300, 400, 500, 600],
    'num_dis_layers': [1, 2, 3, 4, 5],
    'num_dis_hidden': [100, 200, 300, 400, 500],
    'learning_rate': [0.0002, 0.0005, 0.001],
    'noise': [0.05, 0.1, 0.2, 0.3]
}


def compute_kl_divergence_symbolic(real_dist: tf.Tensor, fake_dist: tf.Tensor) -> tf.Tensor:
    epsilon = 1e-8
    real_dist = tf.clip_by_value(real_dist, epsilon, 1.0)
    real_dist = real_dist / (tf.reduce_sum(real_dist) + epsilon)
    fake_dist = tf.clip_by_value(fake_dist, epsilon, 1.0)
    fake_dist = fake_dist / (tf.reduce_sum(fake_dist) + epsilon)
    real_dist_safe = real_dist + epsilon
    fake_dist_safe = fake_dist + epsilon
    kl = tf.reduce_sum(fake_dist_safe * (tf.math.log(fake_dist_safe) - tf.math.log(real_dist_safe)))
    kl = tf.clip_by_value(kl, -100.0, 100.0)
    return kl


def compute_kl_divergence(real_data: np.ndarray, fake_data: np.ndarray, num_bins: int = 10) -> float:
    kl_divs = []
    for col in range(real_data.shape[1]):
        real_col = real_data[:, col]
        fake_col = fake_data[:, col]
        min_val = min(real_col.min(), fake_col.min())
        max_val = max(real_col.max(), fake_col.max())
        real_hist, _ = np.histogram(real_col, bins=num_bins, range=(min_val, max_val))
        fake_hist, _ = np.histogram(fake_col, bins=num_bins, range=(min_val, max_val))
        real_hist = (real_hist + 1e-10) / (real_hist.sum() + 1e-10)
        fake_hist = (fake_hist + 1e-10) / (fake_hist.sum() + 1e-10)
        kl = np.sum(real_hist * (np.log(real_hist) - np.log(fake_hist)))
        kl_divs.append(kl)
    return float(np.mean(kl_divs))


def _compute_kl_numpy(real_data_np: np.ndarray,
                      fake_data_np: np.ndarray,
                      col_details: List[Dict]) -> float:
    try:
        epsilon = 1e-4
        kl_total = 0.0
        col_idx_real = 0
        col_idx_fake = 0
        n_features = 0
        W_real = real_data_np.shape[1]
        W_fake = fake_data_np.shape[1]

        for col_info in col_details:
            n = col_info['n']

            if col_info['type'] == 'value':
                r_end = col_idx_real + 1 + n
                f_end = col_idx_fake + 1 + n
                if n >= 2 and r_end <= W_real and f_end <= W_fake:
                    real_feat = real_data_np[:, col_idx_real + 1 : r_end]
                    fake_feat = fake_data_np[:, col_idx_fake + 1 : f_end]
                else:
                    col_idx_real += 1 + n
                    col_idx_fake += 1 + n
                    continue
                col_idx_real += 1 + n
                col_idx_fake += 1 + n

            else:
                r_end = col_idx_real + n
                f_end = col_idx_fake + n
                if r_end > W_real or f_end > W_fake:
                    col_idx_real += n
                    col_idx_fake += n
                    continue
                real_feat = real_data_np[:, col_idx_real : r_end]
                fake_feat = fake_data_np[:, col_idx_fake : f_end]
                col_idx_real += n
                col_idx_fake += n

            real_dist = real_feat.sum(axis=0) + epsilon
            real_dist /= real_dist.sum()
            fake_dist = fake_feat.sum(axis=0) + epsilon
            fake_dist /= fake_dist.sum()

            real_dist = np.clip(real_dist, epsilon, 1.0)
            real_dist /= real_dist.sum()
            fake_dist = np.clip(fake_dist, epsilon, 1.0)
            fake_dist /= fake_dist.sum()

            log_ratio = np.clip(
                np.log(fake_dist + epsilon) - np.log(real_dist + epsilon),
                -50.0, 50.0)
            kl_feat = max(0.0, min(float(np.sum(fake_dist * log_ratio)), 100.0))
            kl_total += kl_feat
            n_features += 1
            if col_info['type'] == 'value':
                real_scalar = real_data_np[:, col_idx_real - 1 - n]
                fake_scalar = fake_data_np[:, col_idx_fake - 1 - n]
                bins = np.linspace(-1.0, 1.0, 20)
                r_hist, _ = np.histogram(real_scalar, bins=bins, density=True)
                f_hist, _ = np.histogram(fake_scalar, bins=bins, density=True)
                r_hist = np.clip(r_hist, epsilon, None)
                r_hist /= r_hist.sum()
                f_hist = np.clip(f_hist, epsilon, None)
                f_hist /= f_hist.sum()
                kl_scalar = float(np.sum(f_hist * (np.log(f_hist) - np.log(r_hist))))
                kl_total += kl_scalar
                n_features += 1

        if n_features == 0:
            return 0.01
        return kl_total / n_features

    except Exception as e:
        import sys
        print(f'[KL warning] {type(e).__name__}: {e}', file=sys.stderr)
        return 0.01


def smooth_labels(labels: tf.Tensor, smooth: float = 0.1) -> tf.Tensor:
    return labels * (1.0 - smooth) + 0.5 * smooth


def gumbel_softmax(logits, tau=1.0, hard=False):
    gumbel_noise = -tf.math.log(-tf.math.log(tf.random.uniform(tf.shape(logits), 0, 1) + 1e-20) + 1e-20)
    y = logits + gumbel_noise
    y = tf.nn.softmax(y / tau)
    if hard:
        y_hard = tf.one_hot(tf.argmax(y, axis=-1), tf.shape(y)[-1])
        y = y_hard - tf.stop_gradient(y) + y
    return y


@register_keras_serializable(package='TGAN')
class MultiHeadSelfAttention(keras.layers.Layer):
    def __init__(self, d_model, num_heads=4, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self._d_model = d_model
        self._num_heads = num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.depth = d_model // num_heads
        self.Wq = layers.Dense(d_model)
        self.Wk = layers.Dense(d_model)
        self.Wv = layers.Dense(d_model)
        self.dense = layers.Dense(d_model)
    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    def call(self, v, k, q):
        batch_size = tf.shape(q)[0]
        q = self.Wq(q)
        k = self.Wk(k)
        v = self.Wv(v)
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        scaled_attention, _ = self._scaled_dot_product_attention(q, k, v)
        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(scaled_attention, (batch_size, -1, self.d_model))
        output = self.dense(concat_attention)
        return output
    def _scaled_dot_product_attention(self, q, k, v):
        matmul_qk = tf.matmul(q, k, transpose_b=True)
        dk = tf.cast(tf.shape(k)[-1], tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        output = tf.matmul(attention_weights, v)
        return output, attention_weights
    def get_config(self):
        config = super().get_config()
        config.update({'d_model': self._d_model, 'num_heads': self._num_heads})
        return config
    @classmethod
    def from_config(cls, config):
        return cls(**config)


@register_keras_serializable(package='TGAN')
class TransformerBlock(keras.layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, **kwargs):
        super().__init__(**kwargs)
        self._d_model = d_model
        self._num_heads = num_heads
        self._ff_dim = ff_dim
        self.attention = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation='gelu'),
            layers.Dense(d_model),
        ])
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
    def call(self, x, training=False):
        attn_output = self.attention(x, x, x)
        x = self.norm1(x + attn_output)
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        return x
    def get_config(self):
        config = super().get_config()
        config.update({'d_model': self._d_model, 'num_heads': self._num_heads, 'ff_dim': self._ff_dim})
        return config
    @classmethod
    def from_config(cls, config):
        return cls(**config)


@register_keras_serializable(package='TGAN')
class OutputHead(keras.layers.Layer):
    def __init__(self, col_info, **kwargs):
        super().__init__(**kwargs)
        self.col_type = col_info['type']
        self.col_n = col_info['n']
        if col_info['type'] == 'value':
            self.dense_val = layers.Dense(1, activation='tanh', kernel_initializer='glorot_uniform')
            self.dense_mix_hidden = layers.Dense(
                col_info['n'] * 2,
                activation='relu',
                kernel_initializer='glorot_uniform'
            )
            self.batch_norm_mix = layers.BatchNormalization()
            self.dropout_mix = layers.Dropout(0.25)
            self.dense_mix = layers.Dense(
                col_info['n'],
                activation='softmax',
                kernel_initializer=keras.initializers.RandomNormal(stddev=0.15),
                bias_initializer=keras.initializers.RandomNormal(stddev=0.3)
            )
        else:
            self.dense_cat_hidden = layers.Dense(
                col_info['n'] * 2,
                activation='relu',
                kernel_initializer='glorot_uniform'
            )
            self.batch_norm_cat = layers.BatchNormalization()
            self.dropout_cat = layers.Dropout(0.25)
            self.dense_cat = layers.Dense(
                col_info['n'],
                activation='softmax',
                kernel_initializer=keras.initializers.RandomNormal(stddev=0.15),
                bias_initializer=keras.initializers.RandomNormal(stddev=0.3)
            )
    def call(self, x, training=False):
        if self.col_type == 'value':
            val = self.dense_val(x)
            mix_hidden = self.dense_mix_hidden(x)
            mix_hidden = self.batch_norm_mix(mix_hidden, training=training)
            mix_hidden = self.dropout_mix(mix_hidden, training=training)
            mix = self.dense_mix(mix_hidden)
            return [val, mix]
        else:
            cat_hidden = self.dense_cat_hidden(x)
            cat_hidden = self.batch_norm_cat(cat_hidden, training=training)
            cat_hidden = self.dropout_cat(cat_hidden, training=training)
            cat = self.dense_cat(cat_hidden)
            return [cat]
    def get_config(self):
        config = super().get_config()
        config.update({'col_info': {'type': self.col_type, 'n': self.col_n}})
        return config
    @classmethod
    def from_config(cls, config):
        col_info = config.pop('col_info', {'type': 'category', 'n': 2})
        return cls(col_info=col_info, **config)


@register_keras_serializable(package='TGAN')
class TransformerBlockStack(keras.layers.Layer):
    def __init__(self, num_blocks, d_model, num_heads, ff_dim, **kwargs):
        super().__init__(**kwargs)
        self._num_blocks = num_blocks
        self._d_model = d_model
        self._num_heads = num_heads
        self._ff_dim = ff_dim
        self.num_blocks = num_blocks
        for i in range(num_blocks):
            block = TransformerBlock(d_model=d_model, num_heads=num_heads, ff_dim=ff_dim, name=f'trblock_{i}')
            setattr(self, f'block_{i}', block)
    def call(self, x, training=False):
        for i in range(self.num_blocks):
            block = getattr(self, f'block_{i}')
            x = block(x, training=training)
        return x
    def get_config(self):
        config = super().get_config()
        config.update({'num_blocks': self._num_blocks, 'd_model': self._d_model, 'num_heads': self._num_heads, 'ff_dim': self._ff_dim})
        return config
    @classmethod
    def from_config(cls, config):
        return cls(**config)


@register_keras_serializable(package='TGAN')
class OutputHeadStack(keras.layers.Layer):
    def __init__(self, metadata, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = len(metadata['details'])
        self.col_types = [col['type'] for col in metadata['details']]
        self.metadata = metadata
        for i, col in enumerate(metadata['details']):
            head = OutputHead(col, name=f'head_{i}')
            setattr(self, f'head_{i}', head)
    def call(self, x, training=False):
        outputs = []
        for i in range(self.num_heads):
            head = getattr(self, f'head_{i}')
            feature_repr = x[:, i, :]
            head_outputs = head(feature_repr, training=training)
            outputs.append((i, self.col_types[i], head_outputs))
        return outputs
    def get_config(self):
        config = super().get_config()
        config.update({'metadata': self.metadata})
        return config
    @classmethod
    def from_config(cls, config):
        metadata = config.pop('metadata', None)
        if metadata is None:
            raise ValueError("metadata required for OutputHeadStack deserialization")
        return cls(metadata=metadata, **config)


@register_keras_serializable(package='TGAN')
class TransformerGenerator(keras.Model):
    def __init__(self, metadata: Dict, batch_size: int, z_dim: int,
                 num_gen_feature: int, num_heads: int = 4, ff_dim: int = 128, **kwargs):
        super().__init__(**kwargs)
        self._epoch_counter = tf.Variable(0, dtype=tf.int32, trainable=False)
        self.metadata = metadata
        self.batch_size = batch_size
        self.z_dim = z_dim
        self.num_gen_feature = num_gen_feature
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_output_features = len(self.metadata['details'])
        self.entropy_penalty = 0.0
        self.z_project = layers.Dense(self.num_gen_feature)
        self.feature_embeddings = layers.Embedding(
            input_dim=self.num_output_features,
            output_dim=self.num_gen_feature
        )
        self.transformer_stack = TransformerBlockStack(
            num_blocks=2,
            d_model=self.num_gen_feature,
            num_heads=self.num_heads,
            ff_dim=self.ff_dim
        )
        self.label_modulation_scale = layers.Dense(self.num_output_features, name='label_mod_scale')
        self.label_modulation_bias = layers.Dense(self.num_output_features, name='label_mod_bias')
        self.output_head_stack = OutputHeadStack(metadata)
    def call(self, z: tf.Tensor, labels: Optional[tf.Tensor] = None,
             training: bool = False) -> Tuple[List, float]:
        batch_size = tf.shape(z)[0]
        x = self.z_project(z)
        if labels is not None:
            labels_one_hot = tf.one_hot(labels, depth=2)
        else:
            labels_one_hot = tf.zeros([batch_size, 2], dtype=tf.float32)
        x = tf.expand_dims(x, axis=1)
        x = tf.tile(x, [1, self.num_output_features, 1])
        feature_indices = tf.range(self.num_output_features, dtype=tf.int32)
        feature_indices = tf.expand_dims(feature_indices, axis=0)
        feature_indices = tf.tile(feature_indices, [batch_size, 1])
        feature_embeds = self.feature_embeddings(feature_indices)
        x = x + feature_embeds * 1.5
        x = self.transformer_stack(x, training=training)
        if labels is not None:
            label_scale = self.label_modulation_scale(labels_one_hot)
            label_bias = self.label_modulation_bias(labels_one_hot)
            label_scale = tf.expand_dims(label_scale, axis=-1)
            label_bias = tf.expand_dims(label_bias, axis=-1)
            x = x * (1.0 + 2.0 * tf.nn.tanh(label_scale))
            x = x + (0.8 * label_bias)
        outputs = []
        self.entropy_penalty = 0.0
        self.entropy_penalty_continuous = 0.0
        self.entropy_penalty_categorical = 0.0
        head_results = self.output_head_stack(x, training=training)
        num_continuous = 0
        num_categorical = 0
        for i, col_type, head_outputs in head_results:
            if col_type == 'value':
                num_continuous += 1
                val_out = head_outputs[0]
                clust_out = head_outputs[1]
                tau_mix = tf.maximum(0.8, 2.0 * tf.pow(0.995, tf.cast(self._epoch_counter, tf.float32)))
                tau_mix = tf.cast(tau_mix, tf.float32)
                clust_out = gumbel_softmax(clust_out, tau=tau_mix)
                clust_out = tf.clip_by_value(clust_out, 1e-7, 1.0)
                clust_out = clust_out / (tf.reduce_sum(clust_out, axis=1, keepdims=True) + 1e-8)
                entropy_mix = -tf.reduce_sum(clust_out * tf.math.log(clust_out + 1e-8), axis=1)
                n_components = tf.cast(tf.shape(clust_out)[1], tf.float32)
                max_entropy = tf.math.log(n_components)
                min_entropy_threshold = max_entropy * 0.1
                collapse_penalty = tf.reduce_mean(
                    tf.nn.relu(min_entropy_threshold - entropy_mix)
                )
                self.entropy_penalty_continuous += collapse_penalty
                outputs.append(val_out)
                outputs.append(clust_out)
            else:
                num_categorical += 1
                tau = tf.maximum(0.3, 1.0 * tf.pow(0.98, tf.cast(self._epoch_counter, tf.float32)))
                tau = tf.cast(tau, tf.float32)
                cat_out = gumbel_softmax(head_outputs[0], tau=tau)
                cat_out = tf.clip_by_value(cat_out, 1e-7, 1.0)
                cat_out = cat_out / (tf.reduce_sum(cat_out, axis=1, keepdims=True) + 1e-8)
                entropy = tf.reduce_mean(-tf.reduce_sum(cat_out * tf.math.log(cat_out + 1e-8), axis=1))
                num_classes = tf.cast(tf.shape(cat_out)[1], tf.float32)
                entropy_max = tf.math.log(num_classes)
                entropy = tf.clip_by_value(entropy, 0.0, entropy_max)
                normalized_entropy = entropy / (entropy_max + 1e-8)
                self.entropy_penalty_categorical += (1.0 - normalized_entropy)
                outputs.append(cat_out)
        if num_continuous > 0:
            self.entropy_penalty_continuous = self.entropy_penalty_continuous / tf.cast(num_continuous, tf.float32)
        else:
            self.entropy_penalty_continuous = 0.0
        if num_categorical > 0:
            self.entropy_penalty_categorical = self.entropy_penalty_categorical / tf.cast(num_categorical, tf.float32)
        else:
            self.entropy_penalty_categorical = 0.0
        self.entropy_penalty = (0.3 * self.entropy_penalty_continuous +
                                0.7 * self.entropy_penalty_categorical)
        self.entropy_penalty = tf.clip_by_value(self.entropy_penalty, 0.0, 1.0)
        return outputs, self.entropy_penalty
    def get_config(self):
        config = super().get_config()
        config.update({
            "batch_size": int(self.batch_size),
            "z_dim": int(self.z_dim),
            "num_gen_feature": int(self.num_gen_feature),
            "num_heads": int(self.num_heads),
            "ff_dim": int(self.ff_dim),
        })
        return config
    @classmethod
    def from_config(cls, config):
        metadata = _get_deserialization_metadata()
        if metadata is None:
            logger.warning("Deserialization metadata not available, creating minimal structure")
            num_features = config.get('num_heads', 18)
            metadata = {
                'details': [
                    {'name': f'feature_{i}', 'type': 'value'}
                    for i in range(num_features)
                ]
            }
        config['metadata'] = metadata
        return cls(**config)


@register_keras_serializable(package='TGAN')
class TGANDiscriminator(keras.Model):
    def __init__(self, num_dis_layers: int, num_dis_hidden: int,
                 l2_norm: float = 1e-5, n_kernel: int = 10, kernel_dim: int = 10,
                 use_batch_diversity: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.num_dis_layers = num_dis_layers
        self.num_dis_hidden = num_dis_hidden
        self._l2_norm = l2_norm
        self.use_batch_diversity = use_batch_diversity
        self.n_kernel = n_kernel
        self.kernel_dim = kernel_dim
        reg = keras.regularizers.L2(l2_norm)
        for i in range(self.num_dis_layers):
            setattr(self, f'dense_{i}', layers.Dense(self.num_dis_hidden, kernel_regularizer=reg, name=f'd{i}'))
            setattr(self, f'div_proj_{i}',
                    layers.Dense(n_kernel * kernel_dim, use_bias=False, name=f'divproj{i}'))
            setattr(self, f'reproject_{i}',
                    layers.Dense(self.num_dis_hidden, kernel_regularizer=reg, name=f'reproj{i}'))
            setattr(self, f'bn_{i}', layers.BatchNormalization(momentum=0.1, name=f'dbn{i}'))
            setattr(self, f'dropout_{i}', layers.Dropout(0.5, name=f'ddrop{i}'))
        self.out_rf = layers.Dense(1, kernel_regularizer=reg, name='rf')
        self.out_cls = layers.Dense(2, kernel_regularizer=reg, name='cls')
    def _minibatch_discrimination(self, x: tf.Tensor, layer_idx: int) -> tf.Tensor:
        div_proj = getattr(self, f'div_proj_{layer_idx}')
        M = div_proj(x)
        batch_size = tf.shape(x)[0]
        M = tf.reshape(M, [batch_size, self.n_kernel, self.kernel_dim])
        M1 = tf.reshape(M, [batch_size, 1, self.n_kernel, self.kernel_dim])
        M2 = tf.reshape(M, [1, batch_size, self.n_kernel, self.kernel_dim])
        diff = tf.exp(-tf.reduce_sum(tf.abs(M1 - M2), axis=3))
        diversity_vec = tf.reduce_sum(diff, axis=0)
        return diversity_vec
    def call(self, x: tf.Tensor, training: bool = False) -> Tuple[tf.Tensor, tf.Tensor]:
        for i in range(self.num_dis_layers):
            dense = getattr(self, f'dense_{i}')
            reproject = getattr(self, f'reproject_{i}')
            bn = getattr(self, f'bn_{i}')
            dropout = getattr(self, f'dropout_{i}')
            x = dense(x)
            if self.use_batch_diversity:
                diversity_vec = self._minibatch_discrimination(x, i)
                x = tf.concat([x, diversity_vec], axis=1)
                x = reproject(x)
            x = bn(x, training=training)
            x = tf.nn.leaky_relu(x, 0.2)
            x = dropout(x, training=training)
        return self.out_rf(x), self.out_cls(x)
    def get_config(self):
        config = super().get_config()
        config.update({
            "num_dis_layers": self.num_dis_layers,
            "num_dis_hidden": self.num_dis_hidden,
            "l2_norm": self._l2_norm,
            "n_kernel": self.n_kernel,
            "kernel_dim": self.kernel_dim,
            "use_batch_diversity": self.use_batch_diversity,
        })
        return config
    @classmethod
    def from_config(cls, config):
        l2_norm = config.pop('l2_norm', 1e-5)
        return cls(l2_norm=l2_norm, **config)


class TGANModel:
    def __init__(
        self,
        continuous_columns: List,
        label_column: str,
        output: str = 'output',
        gpu: Optional[str] = None,
        max_epoch: int = 50,
        steps_per_epoch: Optional[int] = None,
        save_checkpoints: bool = True,
        save_diagnostics: bool = True,
        log_interval: int = 10,
        batch_size: int = 32,
        z_dim: int = 200,
        noise: float = 0.2,
        l2norm: float = 1e-6,
        learning_rate: float = 1e-4,
        num_gen_feature: int = 200,
        num_dis_layers: int = 2,
        num_dis_hidden: int = 150,
        n_kernel: int = 10,
        kernel_dim: int = 10,
        optimizer: str = 'Adam',
        gen_steps: int = 1,
        kl_weight: float = 1.0,
        num_modes: int = 5,
        lambda_gp: float = 10.0,
        semi_supervised_method: str = 'pseudo_labeling',
        pseudo_label_interval: int = 5,
        pseudo_label_confidence: float = 0.85,
        pseudo_label_start_epoch: int = 5,
        fixmatch_weak_strength: float = 0.5,
        fixmatch_strong_strength: float = 1.0,
        epoch_callback: Optional[Callable[[int, int], None]] = None,
        flexmatch_base_threshold: float = 0.95,
        flexmatch_warmup_epochs: int = 5,
        flexmatch_min_threshold_scale: float = 0.5,
        flexmatch_ema_momentum: float = 0.99,
        flexmatch_unsup_weight: float = 1.0,
        c3_ema_momentum: float = 0.995,
        c3_teacher_blend: float = 0.5,
        c3_unsup_weight: float = 1.0,
        c3_confidence_center: float = 0.80,
        c3_confidence_temperature: float = 0.08,
        c3_disagreement_temperature: float = 0.15,
        c3_temporal_momentum: float = 0.90,
        c3_auc_weight: float = 0.25,
        c3_f1_weight: float = 0.25,
        c3_mmd_weight: float = 1.0,
        c3_generator_utility_weight: float = 0.5,
        c3_tabular_folds: int = 5,
        c3_reference_size: int = 128,
        c3_fixed_step_budget: bool = False,
        c3_step_budget_ratio: float = 1.0,
        abort_on_instability: bool = False,
    ):
        self.continuous_columns = continuous_columns
        self.label_column = label_column
        self.log_dir = os.path.join(output, 'logs')
        self.model_dir = os.path.join(output, 'model')
        self.output = output
        self.max_epoch = max_epoch
        self.steps_per_epoch = steps_per_epoch
        self.save_checkpoints = bool(save_checkpoints)
        self.save_diagnostics = bool(save_diagnostics)
        self.log_interval = max(1, int(log_interval))
        self.epoch_callback = epoch_callback
        self.abort_on_instability = bool(abort_on_instability)
        if self.save_checkpoints or self.save_diagnostics:
            os.makedirs(self.log_dir, exist_ok=True)
            os.makedirs(self.model_dir, exist_ok=True)
        self.batch_size = batch_size
        self.z_dim = z_dim
        self.noise = noise
        self.l2norm = l2norm
        self.learning_rate = learning_rate
        self.num_gen_feature = num_gen_feature
        self.num_dis_layers = num_dis_layers
        self.num_dis_hidden = num_dis_hidden
        self.n_kernel = n_kernel
        self.kernel_dim = kernel_dim
        self.optimizer_name = optimizer
        self.gen_steps = gen_steps
        self.kl_weight = kl_weight
        self.num_modes = num_modes
        self.lambda_gp = lambda_gp
        self.semi_supervised_method = str(semi_supervised_method).strip().lower()
        if self.semi_supervised_method not in (
            'none', 'pseudo_labeling', 'fixmatch', 'flexmatch', 'c3_match'
        ):
            logger.warning(
                f"Unknown semi_supervised_method='{semi_supervised_method}', using 'pseudo_labeling'"
            )
            self.semi_supervised_method = 'pseudo_labeling'
        self.pseudo_label_interval = max(1, int(pseudo_label_interval))
        self.pseudo_label_confidence = float(np.clip(pseudo_label_confidence, 0.0, 1.0))
        self.pseudo_label_start_epoch = max(0, int(pseudo_label_start_epoch))
        self.fixmatch_weak_strength = float(max(0.0, fixmatch_weak_strength))
        self.fixmatch_strong_strength = float(max(0.0, fixmatch_strong_strength))

        self.flexmatch_base_threshold = float(np.clip(flexmatch_base_threshold, 0.0, 1.0))
        self.flexmatch_warmup_epochs = max(0, int(flexmatch_warmup_epochs))
        self.flexmatch_min_threshold_scale = float(np.clip(flexmatch_min_threshold_scale, 0.05, 1.0))
        self.flexmatch_ema_momentum = float(np.clip(flexmatch_ema_momentum, 0.0, 0.9999))
        self.flexmatch_unsup_weight = float(max(0.0, flexmatch_unsup_weight))
        self._flexmatch_class_counts = None
        self._flexmatch_epoch = None
        self.c3_ema_momentum = float(np.clip(c3_ema_momentum, 0.0, 0.99999))
        self.c3_teacher_blend = float(np.clip(c3_teacher_blend, 0.0, 1.0))
        self.c3_unsup_weight = float(max(0.0, c3_unsup_weight))
        self.c3_confidence_center = float(np.clip(c3_confidence_center, 0.5, 0.999))
        self.c3_confidence_temperature = float(max(1e-3, c3_confidence_temperature))
        self.c3_disagreement_temperature = float(max(1e-3, c3_disagreement_temperature))
        self.c3_temporal_momentum = float(np.clip(c3_temporal_momentum, 0.0, 0.9999))
        self.c3_auc_weight = float(max(0.0, c3_auc_weight))
        self.c3_f1_weight = float(max(0.0, c3_f1_weight))
        self.c3_mmd_weight = float(max(0.0, c3_mmd_weight))
        self.c3_generator_utility_weight = float(max(0.0, c3_generator_utility_weight))
        self.c3_tabular_folds = max(2, int(c3_tabular_folds))
        self.c3_reference_size = max(8, int(c3_reference_size))
        self.c3_fixed_step_budget = bool(c3_fixed_step_budget)
        self.c3_step_budget_ratio = float(
            np.clip(c3_step_budget_ratio, 0.10, 1.0)
        )
        self.c3_teacher = None
        self._c3_tabular_teacher_probs = None
        self._c3_prediction_ema = None
        self._c3_class_references = {}
        if gpu:
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu
            logger.info(f"Using GPU: {gpu}")
        self.generator: Optional[TransformerGenerator] = None
        self.discriminator: Optional[TGANDiscriminator] = None
        self.preprocessor: Optional[object] = None
        self._flexmatch_last_thresholds = None
        self.metadata: Optional[Dict] = None
        self.data_array: Optional[np.ndarray] = None
        self._feature_wd_weights: Optional[tf.Tensor] = None
        self.gen_optimizer: Optional[keras.optimizers.Optimizer] = None
        self.disc_optimizer: Optional[keras.optimizers.Optimizer] = None
        self.real_batch_data: Optional[tf.Tensor] = None
        self.current_batch_idx: int = 0
        self.best_wd: float = float('inf')
        self.best_model_path: str = os.path.join(self.model_dir, 'best_wd_model')

    def _get_gen_optimizer(self) -> keras.optimizers.Optimizer:
        if self.optimizer_name == 'Adam':
            return keras.optimizers.Adam(
                learning_rate=self.learning_rate,
                beta_1=0.5,
                beta_2=0.9,
                epsilon=1e-7
            )
        elif self.optimizer_name == 'SGD':
            return keras.optimizers.SGD(learning_rate=self.learning_rate, momentum=0.9)
        elif self.optimizer_name == 'Adadelta':
            return keras.optimizers.Adadelta(learning_rate=self.learning_rate)
        else:
            return keras.optimizers.Adam(learning_rate=self.learning_rate, beta_1=0.4)

    def _get_disc_optimizer(self) -> keras.optimizers.Optimizer:
        if self.optimizer_name == 'Adam':
            return keras.optimizers.Adam(
                learning_rate=self.learning_rate,
                beta_1=0.5,
                beta_2=0.9,
                epsilon=1e-7
            )
        elif self.optimizer_name == 'SGD':
            return keras.optimizers.SGD(learning_rate=self.learning_rate, momentum=0.9)
        elif self.optimizer_name == 'Adadelta':
            return keras.optimizers.Adadelta(learning_rate=self.learning_rate)
        else:
            return keras.optimizers.Adam(learning_rate=self.learning_rate, beta_1=0.5)

    def _get_optimizer(self) -> keras.optimizers.Optimizer:
        if self.gen_optimizer is None:
            raise RuntimeError("fit() must be called before accessing optimizer")
        logger.warning("_get_optimizer is deprecated - use gen_optimizer or disc_optimizer")
        return self.gen_optimizer

    def _build_category_noise_mask(self) -> tf.Tensor:
        mask_cols = []
        for col_info in self.metadata['details']:
            n = col_info.get('n', 1)
            if col_info['type'] == 'value':
                scalar_mask = np.array([0.05], dtype=np.float32)
                mix_mask = np.zeros(n, dtype=np.float32)
                mask_cols.append(np.concatenate([scalar_mask, mix_mask]))
            else:
                mask_cols.append(np.ones(n, dtype=np.float32))
        return tf.constant(np.concatenate(mask_cols), dtype=tf.float32)

    @tf.function
    def _compute_gradient_penalty(self, real_data: tf.Tensor, fake_data: tf.Tensor) -> tf.Tensor:
        raise NotImplementedError("GP is computed inline - this method is deprecated")
        grad_norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-8)
        gp = tf.reduce_mean(tf.square(grad_norm - 1.0))
        return gp

    @staticmethod
    def _c3_temperature_scale(probabilities: np.ndarray, labels: np.ndarray) -> float:
        probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        labels = np.asarray(labels, dtype=np.float64)
        logits = np.log(probabilities / (1.0 - probabilities))
        best_temperature = 1.0
        best_loss = float('inf')
        for temperature in np.linspace(0.5, 3.0, 51):
            scaled = 1.0 / (1.0 + np.exp(-logits / temperature))
            loss = -np.mean(
                labels * np.log(scaled + 1e-8)
                + (1.0 - labels) * np.log(1.0 - scaled + 1e-8)
            )
            if loss < best_loss:
                best_loss = float(loss)
                best_temperature = float(temperature)
        return best_temperature

    def _fit_c3_tabular_teacher(
        self,
        data_labeled: np.ndarray,
        labels_labeled: np.ndarray,
        data_unlabeled: np.ndarray,
    ) -> None:
        n_unlabeled = len(data_unlabeled)
        if n_unlabeled == 0:
            self._c3_tabular_teacher_probs = tf.constant(
                np.empty((0, 2), dtype=np.float32)
            )
            self._c3_prediction_ema = tf.Variable(
                np.empty((0, 2), dtype=np.float32),
                trainable=False,
                name='c3_prediction_ema',
            )
            return

        try:
            from catboost import CatBoostClassifier
            from sklearn.model_selection import StratifiedKFold

            labels_labeled = np.asarray(labels_labeled, dtype=np.int32)
            class_counts = np.bincount(labels_labeled, minlength=2)
            n_splits = min(self.c3_tabular_folds, int(np.min(class_counts)))
            if n_splits < 2:
                raise ValueError('C3-Match requires at least two labeled samples per class')

            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof_probabilities = np.zeros(len(labels_labeled), dtype=np.float64)
            unlabeled_predictions = []
            for fold, (train_indices, valid_indices) in enumerate(
                splitter.split(data_labeled, labels_labeled)
            ):
                teacher = CatBoostClassifier(
                    iterations=150,
                    depth=5,
                    learning_rate=0.05,
                    loss_function='Logloss',
                    verbose=0,
                    random_seed=42 + fold,
                    allow_writing_files=False,
                    thread_count=1,
                )
                teacher.fit(data_labeled[train_indices], labels_labeled[train_indices])
                oof_probabilities[valid_indices] = teacher.predict_proba(
                    data_labeled[valid_indices]
                )[:, 1]
                unlabeled_predictions.append(
                    teacher.predict_proba(data_unlabeled)[:, 1]
                )

            temperature = self._c3_temperature_scale(
                oof_probabilities, labels_labeled
            )
            mean_probability = np.mean(unlabeled_predictions, axis=0)
            mean_probability = np.clip(mean_probability, 1e-6, 1.0 - 1e-6)
            logits = np.log(mean_probability / (1.0 - mean_probability))
            probability_class_1 = 1.0 / (1.0 + np.exp(-logits / temperature))
            logger.info(
                'C3 CatBoost teacher: %s folds, calibration temperature=%.2f',
                n_splits,
                temperature,
            )
        except Exception as error:
            logger.warning('C3 CatBoost teacher fallback to class prior: %s', error)
            probability_class_1 = np.full(
                n_unlabeled, self.label_ratio_class_1, dtype=np.float64
            )

        probabilities = np.column_stack(
            [1.0 - probability_class_1, probability_class_1]
        ).astype(np.float32)
        self._c3_tabular_teacher_probs = tf.constant(probabilities, dtype=tf.float32)
        self._c3_prediction_ema = tf.Variable(
            probabilities,
            trainable=False,
            name='c3_prediction_ema',
        )

    def _initialize_c3_distribution_targets(
        self,
        data_labeled: np.ndarray,
        labels_labeled: np.ndarray,
        data_unlabeled: np.ndarray,
    ) -> None:
        tabular_probs = self._c3_tabular_teacher_probs.numpy()
        if len(data_unlabeled):
            confidence = np.max(tabular_probs, axis=1)
            reliability = 1.0 / (
                1.0
                + np.exp(
                    -(confidence - self.c3_confidence_center)
                    / self.c3_confidence_temperature
                )
            )
        else:
            reliability = np.empty((0,), dtype=np.float32)

        combined_data = np.concatenate([data_labeled, data_unlabeled], axis=0)
        hard_labeled = np.eye(2, dtype=np.float32)[labels_labeled.astype(np.int32)]
        soft_unlabeled = tabular_probs * reliability[:, None]
        class_weights = np.concatenate([hard_labeled, soft_unlabeled], axis=0)

        for class_id in (0, 1):
            weights = class_weights[:, class_id]
            weighted_mean = np.sum(combined_data * weights[:, None], axis=0)
            weighted_mean /= np.sum(weights) + 1e-8
            self._real_feature_marginals_per_class[class_id] = tf.constant(
                weighted_mean[None, :].astype(np.float32)
            )

            labeled_reference = data_labeled[labels_labeled == class_id]
            if len(data_unlabeled):
                pseudo_class = np.argmax(tabular_probs, axis=1)
                accepted = (
                    (pseudo_class == class_id)
                    & (np.max(tabular_probs, axis=1) >= self.c3_confidence_center)
                )
                reference = np.concatenate(
                    [labeled_reference, data_unlabeled[accepted]], axis=0
                )
            else:
                reference = labeled_reference
            if len(reference) > self.c3_reference_size:
                rng = np.random.default_rng(42 + class_id)
                reference = reference[
                    rng.choice(len(reference), self.c3_reference_size, replace=False)
                ]
            self._c3_class_references[class_id] = tf.constant(
                reference.astype(np.float32)
            )

        soft_targets = np.concatenate(
            [labels_labeled.astype(np.float32), tabular_probs[:, 1]], axis=0
        )
        sample_weights = np.concatenate(
            [np.ones(len(labels_labeled), dtype=np.float32), reliability], axis=0
        )
        weight_sum = np.sum(sample_weights) + 1e-8
        feature_mean = np.sum(combined_data * sample_weights[:, None], axis=0) / weight_sum
        target_mean = np.sum(soft_targets * sample_weights) / weight_sum
        centered_features = combined_data - feature_mean
        centered_targets = soft_targets - target_mean
        covariance = np.sum(
            centered_features * centered_targets[:, None] * sample_weights[:, None],
            axis=0,
        ) / weight_sum
        feature_std = np.sqrt(
            np.sum(centered_features ** 2 * sample_weights[:, None], axis=0)
            / weight_sum
            + 1e-8
        )
        target_std = np.sqrt(
            np.sum(centered_targets ** 2 * sample_weights) / weight_sum + 1e-8
        )
        self._real_feature_label_corr = tf.constant(
            (covariance / (feature_std * target_std + 1e-8)).astype(np.float32)
        )

    def _initialize_c3_neural_teacher(self, dummy_data: tf.Tensor) -> None:
        self.c3_teacher = TGANDiscriminator(
            self.num_dis_layers,
            self.num_dis_hidden,
            self.l2norm,
            n_kernel=self.n_kernel,
            kernel_dim=self.kernel_dim,
        )
        _ = self.c3_teacher(dummy_data, training=False)
        self.c3_teacher.set_weights(self.discriminator.get_weights())
        self.c3_teacher.trainable = False

    def _initialize_flexmatch_state(self) -> None:
        initial_counts = np.zeros(2, dtype=np.float32)
        initial_thresholds = np.full(
            2, self.flexmatch_base_threshold, dtype=np.float32
        )
        if self._flexmatch_class_counts is None:
            self._flexmatch_class_counts = tf.Variable(
                initial_counts, trainable=False, name="flexmatch_class_counts"
            )
            self._flexmatch_epoch = tf.Variable(
                0, trainable=False, dtype=tf.int32, name="flexmatch_epoch"
            )
            self._flexmatch_last_thresholds = tf.Variable(
                initial_thresholds,
                trainable=False,
                name="flexmatch_last_thresholds",
            )
        else:
            self._flexmatch_class_counts.assign(initial_counts)
            self._flexmatch_epoch.assign(0)
            self._flexmatch_last_thresholds.assign(initial_thresholds)

    def _flexmatch_unlabeled_loss(self) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        if self.data_unlabeled is None or len(self.data_unlabeled) == 0:
            zero = tf.constant(0.0, dtype=tf.float32)
            return zero, zero, zero

        indices = tf.random.uniform(
            [self.batch_size],
            minval=0,
            maxval=tf.shape(self.data_unlabeled_tf)[0],
            dtype=tf.int32,
        )
        unlabeled_batch = tf.gather(self.data_unlabeled_tf, indices)
        weak = self._apply_tabular_augmentation(
            unlabeled_batch, self.fixmatch_weak_strength
        )
        strong = self._apply_tabular_augmentation(
            unlabeled_batch, self.fixmatch_strong_strength
        )
        _, weak_logits = self.discriminator(weak, training=False)
        probabilities = tf.stop_gradient(tf.nn.softmax(weak_logits, axis=1))
        confidences = tf.reduce_max(probabilities, axis=1)
        pseudo_labels = tf.stop_gradient(
            tf.argmax(probabilities, axis=1, output_type=tf.int32)
        )

        max_count = tf.reduce_max(self._flexmatch_class_counts)
        learning_progress = tf.where(
            max_count > 0.0,
            self._flexmatch_class_counts / (max_count + 1e-8),
            tf.ones_like(self._flexmatch_class_counts),
        )
        learning_progress = tf.maximum(
            learning_progress, self.flexmatch_min_threshold_scale
        )
        thresholds = self.flexmatch_base_threshold * learning_progress
        thresholds = tf.where(
            self._flexmatch_epoch < self.flexmatch_warmup_epochs,
            tf.fill([2], tf.cast(self.flexmatch_base_threshold, tf.float32)),
            thresholds,
        )
        self._flexmatch_last_thresholds.assign(thresholds)
        mask = tf.cast(
            confidences >= tf.gather(thresholds, pseudo_labels), tf.float32
        )
        batch_counts = tf.math.unsorted_segment_sum(mask, pseudo_labels, 2)
        momentum = tf.cast(self.flexmatch_ema_momentum, tf.float32)
        self._flexmatch_class_counts.assign(
            momentum * self._flexmatch_class_counts
            + (1.0 - momentum) * batch_counts
        )

        _, strong_logits = self.discriminator(strong, training=True)
        per_sample_loss = keras.losses.sparse_categorical_crossentropy(
            pseudo_labels, strong_logits, from_logits=True
        )
        loss = tf.reduce_sum(mask * per_sample_loss) / (tf.reduce_sum(mask) + 1e-8)
        return loss, tf.reduce_mean(mask), tf.reduce_mean(thresholds)

    @staticmethod
    def _c3_soft_f1_loss(
        targets: tf.Tensor,
        probabilities: tf.Tensor,
        weights: Optional[tf.Tensor] = None,
    ) -> tf.Tensor:
        targets = tf.cast(targets, tf.float32)
        probabilities = tf.cast(probabilities, tf.float32)
        if weights is None:
            weights = tf.ones_like(targets)
        weights = tf.cast(weights, tf.float32)
        true_positive = tf.reduce_sum(weights * targets * probabilities)
        false_positive = tf.reduce_sum(weights * (1.0 - targets) * probabilities)
        false_negative = tf.reduce_sum(weights * targets * (1.0 - probabilities))
        soft_f1 = (2.0 * true_positive + 1e-8) / (
            2.0 * true_positive + false_positive + false_negative + 1e-8
        )
        return 1.0 - soft_f1

    @staticmethod
    def _c3_pairwise_auc_loss(
        targets: tf.Tensor,
        scores: tf.Tensor,
        weights: Optional[tf.Tensor] = None,
    ) -> tf.Tensor:
        targets = tf.cast(targets, tf.float32)
        scores = tf.cast(scores, tf.float32)
        if weights is None:
            weights = tf.ones_like(targets)
        weights = tf.cast(weights, tf.float32)
        pair_weights = (
            targets[:, None]
            * (1.0 - targets[None, :])
            * weights[:, None]
            * weights[None, :]
        )
        score_differences = scores[:, None] - scores[None, :]
        pair_losses = tf.nn.softplus(-score_differences)
        return tf.reduce_sum(pair_weights * pair_losses) / (
            tf.reduce_sum(pair_weights) + 1e-8
        )

    def _apply_c3_tabular_augmentation(
        self, data: tf.Tensor, strength: float
    ) -> tf.Tensor:
        if strength <= 0.0:
            return data

        donor_indices = tf.random.shuffle(tf.range(tf.shape(data)[0]))
        donor_data = tf.gather(data, donor_indices)
        replacement_probability = min(0.35, 0.15 * float(strength))
        mixture_ratio = min(0.25, 0.10 * float(strength))
        result_blocks = []
        col_idx = 0
        for col_info in self.metadata['details']:
            n = col_info['n']
            if col_info['type'] == 'category':
                block = data[:, col_idx:col_idx + n]
                donor_block = donor_data[:, col_idx:col_idx + n]
                replace = tf.random.uniform([tf.shape(data)[0], 1]) < replacement_probability
                block = tf.where(replace, donor_block, block)
                block = tf.nn.relu(block)
                block /= tf.reduce_sum(block, axis=1, keepdims=True) + 1e-8
                result_blocks.append(block)
                col_idx += n
            else:
                scalar = data[:, col_idx:col_idx + 1]
                scalar_noise = tf.random.normal(tf.shape(scalar))
                scalar += scalar_noise * self.noise * 0.10 * float(strength)
                scalar = tf.clip_by_value(scalar, -1.0, 1.0)
                if n > 0:
                    mix = data[:, col_idx + 1:col_idx + 1 + n]
                    donor_mix = donor_data[:, col_idx + 1:col_idx + 1 + n]
                    mix = (1.0 - mixture_ratio) * mix + mixture_ratio * donor_mix
                    mix = tf.nn.relu(mix)
                    mix /= tf.reduce_sum(mix, axis=1, keepdims=True) + 1e-8
                    result_blocks.append(tf.concat([scalar, mix], axis=1))
                else:
                    result_blocks.append(scalar)
                col_idx += 1 + n
        return tf.concat(result_blocks, axis=1)

    def _c3_unlabeled_loss(
        self,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        if self.data_unlabeled is None or len(self.data_unlabeled) == 0:
            zero = tf.constant(0.0, dtype=tf.float32)
            return zero, zero, zero, zero, zero

        indices = tf.random.uniform(
            [self.batch_size],
            minval=0,
            maxval=tf.shape(self.data_unlabeled_tf)[0],
            dtype=tf.int32,
        )
        unlabeled_batch = tf.gather(self.data_unlabeled_tf, indices)
        weak = self._apply_c3_tabular_augmentation(
            unlabeled_batch, self.fixmatch_weak_strength
        )
        strong = self._apply_c3_tabular_augmentation(
            unlabeled_batch, self.fixmatch_strong_strength
        )

        _, neural_logits = self.c3_teacher(weak, training=False)
        neural_probabilities = tf.nn.softmax(neural_logits, axis=1)
        tabular_probabilities = tf.gather(self._c3_tabular_teacher_probs, indices)
        temporal_probabilities = tf.gather(self._c3_prediction_ema, indices)

        consensus = (
            self.c3_teacher_blend * tabular_probabilities
            + (1.0 - self.c3_teacher_blend) * neural_probabilities
        )
        target_prior = tf.constant(
            [1.0 - self.label_ratio_class_1, self.label_ratio_class_1],
            dtype=tf.float32,
        )
        predicted_prior = tf.reduce_mean(consensus, axis=0)
        consensus = consensus * target_prior / (predicted_prior + 1e-8)
        consensus /= tf.reduce_sum(consensus, axis=1, keepdims=True) + 1e-8
        consensus = tf.stop_gradient(consensus)

        confidence = tf.reduce_max(consensus, axis=1)
        confidence_weight = tf.sigmoid(
            (confidence - self.c3_confidence_center)
            / self.c3_confidence_temperature
        )
        disagreement = tf.reduce_mean(
            tf.abs(tabular_probabilities - neural_probabilities), axis=1
        )
        agreement_weight = tf.exp(
            -disagreement / self.c3_disagreement_temperature
        )
        temporal_change = tf.reduce_mean(
            tf.abs(consensus - temporal_probabilities), axis=1
        )
        stability_weight = tf.exp(
            -temporal_change / self.c3_disagreement_temperature
        )
        weights = tf.stop_gradient(
            confidence_weight * agreement_weight * stability_weight
        )

        updated_temporal = (
            self.c3_temporal_momentum * temporal_probabilities
            + (1.0 - self.c3_temporal_momentum) * consensus
        )
        self._c3_prediction_ema.scatter_nd_update(
            tf.expand_dims(indices, axis=1), updated_temporal
        )

        _, student_logits = self.discriminator(strong, training=True)
        log_probabilities = tf.nn.log_softmax(student_logits, axis=1)
        consistency_per_sample = -tf.reduce_sum(consensus * log_probabilities, axis=1)
        consistency_loss = tf.reduce_sum(weights * consistency_per_sample) / (
            tf.reduce_sum(weights) + 1e-8
        )
        student_probability = tf.nn.softmax(student_logits, axis=1)[:, 1]
        soft_targets = consensus[:, 1]
        auc_loss = self._c3_pairwise_auc_loss(
            soft_targets, student_logits[:, 1] - student_logits[:, 0], weights
        )
        f1_loss = self._c3_soft_f1_loss(
            soft_targets, student_probability, weights
        )
        total_loss = (
            consistency_loss
            + self.c3_auc_weight * auc_loss
            + self.c3_f1_weight * f1_loss
        )
        return total_loss, tf.reduce_mean(weights), consistency_loss, auc_loss, f1_loss

    @tf.function
    def _train_discriminator_step(self, real_data: tf.Tensor, labels: tf.Tensor) -> Dict:
        z = tf.random.normal([self.batch_size, self.z_dim])
        with tf.GradientTape() as disc_tape:
            cat_noise = tf.random.uniform(tf.shape(real_data), minval=0.0, maxval=self.noise)
            real_data_noisy = real_data + cat_noise * self._cat_noise_mask
            result_blocks = []
            col_idx = 0
            for col_info in self.metadata['details']:
                feature_width = col_info['n'] if col_info['type'] == 'category' else (1 + col_info['n'])
                block = real_data_noisy[:, col_idx:col_idx + feature_width]
                if col_info['type'] == 'category':
                    block_sum = tf.reduce_sum(block, axis=1, keepdims=True) + 1e-8
                    block = block / block_sum
                result_blocks.append(block)
                col_idx += feature_width
            real_data_noisy = tf.concat(result_blocks, axis=1)
            real_data_noisy = tf.clip_by_value(real_data_noisy, 0.0, 1.0)
            fake_outputs, _ = self.generator(z, labels=labels, training=False)
            fake_data = tf.concat(fake_outputs, axis=1)
            alpha = tf.random.uniform([self.batch_size, 1], 0.0, 1.0)
            interpolated = real_data_noisy + alpha * (fake_data - real_data_noisy)
            with tf.GradientTape() as interp_tape:
                interp_tape.watch(interpolated)
                pred_interp, _ = self.discriminator(interpolated, training=True)
            grads = interp_tape.gradient(pred_interp, interpolated)
            grad_norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-8)
            gp = tf.reduce_mean(tf.square(grad_norm - 1.0))
            disc_real_rf, disc_real_cls = self.discriminator(real_data_noisy, training=True)
            disc_fake_rf, _ = self.discriminator(fake_data, training=False)
            w_distance = tf.reduce_mean(disc_fake_rf) - tf.reduce_mean(disc_real_rf)
            epsilon = 1e-8
            weight_0 = 1.0 / (1.0 - self.label_ratio_class_1 + epsilon)
            weight_1 = 1.0 / (self.label_ratio_class_1 + epsilon)
            weight_mean = (1.0 - self.label_ratio_class_1) * weight_0 + self.label_ratio_class_1 * weight_1
            weight_0 = weight_0 / (weight_mean + epsilon)
            weight_1 = weight_1 / (weight_mean + epsilon)
            sample_weights = tf.where(tf.equal(labels, 1), weight_1, weight_0)
            sample_weights = tf.cast(sample_weights, tf.float32)
            cls_loss = tf.reduce_mean(
                sample_weights * keras.losses.sparse_categorical_crossentropy(labels, disc_real_cls, from_logits=True)
            )
            cls_loss = tf.clip_by_value(cls_loss, 0.0, 100.0)

            c3_supervised_auc_loss = tf.constant(0.0, dtype=tf.float32)
            c3_supervised_f1_loss = tf.constant(0.0, dtype=tf.float32)
            classification_objective = cls_loss
            if self.semi_supervised_method == 'c3_match':
                real_probabilities = tf.nn.softmax(disc_real_cls, axis=1)[:, 1]
                real_scores = disc_real_cls[:, 1] - disc_real_cls[:, 0]
                c3_supervised_auc_loss = self._c3_pairwise_auc_loss(
                    tf.cast(labels, tf.float32), real_scores, sample_weights
                )
                c3_supervised_f1_loss = self._c3_soft_f1_loss(
                    tf.cast(labels, tf.float32), real_probabilities, sample_weights
                )
                classification_objective = (
                    cls_loss
                    + self.c3_auc_weight * c3_supervised_auc_loss
                    + self.c3_f1_weight * c3_supervised_f1_loss
                )
            flexmatch_loss = tf.constant(0.0, dtype=tf.float32)
            flexmatch_mask_rate = tf.constant(0.0, dtype=tf.float32)
            if self.semi_supervised_method == 'flexmatch':
                flexmatch_loss, flexmatch_mask_rate, _ = self._flexmatch_unlabeled_loss()
                flexmatch_loss = tf.clip_by_value(flexmatch_loss, 0.0, 100.0)

            c3_loss = tf.constant(0.0, dtype=tf.float32)
            c3_mean_weight = tf.constant(0.0, dtype=tf.float32)
            if self.semi_supervised_method == 'c3_match':
                c3_loss, c3_mean_weight, _, _, _ = self._c3_unlabeled_loss()
                c3_loss = tf.clip_by_value(c3_loss, 0.0, 100.0)

            d_loss = w_distance + self.lambda_gp * gp + 10.0 * (
                classification_objective
                + self.flexmatch_unsup_weight * flexmatch_loss
                + self.c3_unsup_weight * c3_loss
            )
            d_loss = tf.clip_by_value(d_loss, -5000.0, 5000.0)
            d_loss = tf.debugging.check_numerics(d_loss, "Discriminator loss is NaN or Inf")
        disc_grads = disc_tape.gradient(d_loss, self.discriminator.trainable_variables)
        disc_grads = [tf.clip_by_norm(g, 1.0) if g is not None else g for g in disc_grads]
        self.disc_optimizer.apply_gradients(
            [(g, v) for g, v in zip(disc_grads, self.discriminator.trainable_variables) if g is not None]
        )

        if self.semi_supervised_method == 'c3_match':
            momentum = tf.cast(self.c3_ema_momentum, tf.float32)
            for teacher_variable, student_variable in zip(
                self.c3_teacher.variables, self.discriminator.variables
            ):
                teacher_variable.assign(
                    momentum * teacher_variable
                    + (1.0 - momentum) * tf.cast(student_variable, tf.float32)
                )
        return {
            'd_loss': d_loss, 'cls_loss': cls_loss,
            'flexmatch_loss': flexmatch_loss, 'flexmatch_mask_rate': flexmatch_mask_rate,
            'c3_loss': c3_loss, 'c3_mean_weight': c3_mean_weight,
            'c3_supervised_auc_loss': c3_supervised_auc_loss,
            'c3_supervised_f1_loss': c3_supervised_f1_loss,
            'w_distance': w_distance, 'gp': gp,
        }

    def _create_balanced_labels(self) -> tf.Tensor:
        num_class_1 = max(1, int(np.round(self.batch_size * self.label_ratio_class_1)))
        num_class_0 = self.batch_size - num_class_1
        assert num_class_0 + num_class_1 == self.batch_size, f"Label count mismatch: {num_class_0} + {num_class_1} != {self.batch_size}"
        class_0 = tf.zeros([num_class_0], dtype=tf.int32)
        class_1 = tf.ones([num_class_1], dtype=tf.int32)
        labels = tf.concat([class_0, class_1], axis=0)
        indices = tf.random.shuffle(tf.range(self.batch_size))
        shuffled_labels = tf.gather(labels, indices)
        return shuffled_labels

    @staticmethod
    def _c3_rbf_mmd(first: tf.Tensor, second: tf.Tensor) -> tf.Tensor:
        first = tf.cast(first, tf.float32)
        second = tf.cast(second, tf.float32)

        def compute_mmd():
            feature_count = tf.cast(tf.shape(first)[1], tf.float32)

            def squared_distance(left, right):
                difference = left[:, None, :] - right[None, :, :]
                return tf.reduce_sum(tf.square(difference), axis=2) / (
                    feature_count + 1e-8
                )

            distance_xx = squared_distance(first, first)
            distance_yy = squared_distance(second, second)
            distance_xy = squared_distance(first, second)
            bandwidths = tf.constant([0.10, 0.25, 0.50, 1.00], dtype=tf.float32)

            def kernel(distance):
                values = tf.exp(
                    -distance[:, :, None]
                    / (2.0 * tf.square(bandwidths)[None, None, :] + 1e-8)
                )
                return tf.reduce_mean(values, axis=2)

            value = (
                tf.reduce_mean(kernel(distance_xx))
                + tf.reduce_mean(kernel(distance_yy))
                - 2.0 * tf.reduce_mean(kernel(distance_xy))
            )
            return tf.maximum(value, 0.0)

        has_samples = tf.logical_and(tf.shape(first)[0] > 0, tf.shape(second)[0] > 0)
        return tf.cond(
            has_samples,
            compute_mmd,
            lambda: tf.constant(0.0, dtype=tf.float32),
        )

    def _c3_conditional_mmd(
        self, fake_data: tf.Tensor, gen_labels: tf.Tensor
    ) -> tf.Tensor:
        losses = []
        for class_id in (0, 1):
            fake_class = tf.boolean_mask(fake_data, tf.equal(gen_labels, class_id))
            losses.append(
                self._c3_rbf_mmd(fake_class, self._c3_class_references[class_id])
            )
        return tf.reduce_mean(tf.stack(losses))

    @tf.function
    def _train_generator_step_with_label(self, real_data: tf.Tensor, gen_labels: tf.Tensor, real_feature_label_corr: Optional[tf.Tensor] = None) -> Dict:
        z = tf.random.normal([self.batch_size, self.z_dim])
        with tf.GradientTape() as gen_tape:
            fake_outputs, gen_entropy = self.generator(z, labels=gen_labels, training=True)
            fake_data = tf.concat(fake_outputs, axis=1)
            disc_fake_rf, disc_fake_cls = self.discriminator(fake_data, training=False)
            g_loss_wgan = -tf.reduce_mean(disc_fake_rf)
            g_loss_cls = tf.reduce_mean(
                keras.losses.sparse_categorical_crossentropy(gen_labels, disc_fake_cls, from_logits=True)
            )
            g_loss_cls = tf.clip_by_value(g_loss_cls, 0.0, 100.0)
            mask_0 = tf.cast(tf.equal(gen_labels, 0), tf.float32)[:, tf.newaxis]
            mask_1 = tf.cast(tf.equal(gen_labels, 1), tf.float32)[:, tf.newaxis]
            real_marginal_0 = self._real_feature_marginals_per_class[0]
            real_marginal_1 = self._real_feature_marginals_per_class[1]
            fake_marginal_0 = tf.reduce_sum(fake_data * mask_0, axis=0, keepdims=True) / (tf.reduce_sum(mask_0) + 1e-8)
            fake_marginal_1 = tf.reduce_sum(fake_data * mask_1, axis=0, keepdims=True) / (tf.reduce_sum(mask_1) + 1e-8)

            scalar_diffs = []
            cat_diffs = []
            col_idx = 0

            for col_info in self.metadata['details']:
                feature_type = col_info['type']
                n = col_info['n']
                width = 1 + n if feature_type == 'value' else n

                if feature_type == 'value':
                    fake_scalar = fake_data[:, col_idx:col_idx+1]
                    real_scalar = real_data[:, col_idx:col_idx+1]

                    fake_sorted_0 = tf.sort(fake_scalar[:, 0])
                    real_sorted_0 = tf.sort(real_scalar[:, 0])
                    scalar_diffs.append(tf.reduce_mean(tf.abs(fake_sorted_0 - real_sorted_0)))
                else:
                    fake_cat_0 = fake_marginal_0[:, col_idx:col_idx+width]
                    real_cat_0 = real_marginal_0[:, col_idx:col_idx+width]

                    cat_diffs.append(tf.reduce_mean(tf.abs(fake_cat_0 - real_cat_0)))

                col_idx += width

            marginal_loss_scalar = tf.reduce_mean(scalar_diffs) if scalar_diffs else 0.0
            marginal_loss_cat = tf.reduce_mean(cat_diffs) if cat_diffs else 0.0

            marginal_loss = 3.0 * marginal_loss_scalar + 1.0 * marginal_loss_cat
            marginal_loss = tf.clip_by_value(marginal_loss, 0.0, 10.0)
            entropy_penalty = 1.0 - gen_entropy
            entropy_penalty = tf.clip_by_value(entropy_penalty, 0.0, 1.0)
            correlation_loss = self._compute_correlation_loss(fake_data, real_data)
            if hasattr(self, '_real_feature_label_corr') and self._real_feature_label_corr is not None:
                gen_labels_float = tf.cast(gen_labels, tf.float32)
                label_mean = tf.reduce_mean(gen_labels_float)
                label_centered = gen_labels_float - label_mean
                fake_mean = tf.reduce_mean(fake_data, axis=0)
                fake_centered = fake_data - fake_mean
                fake_std = tf.math.reduce_std(fake_data, axis=0) + 1e-8
                label_std = tf.math.reduce_std(gen_labels_float) + 1e-8
                fake_corr = tf.reduce_mean(
                    label_centered[:, tf.newaxis] * fake_centered, axis=0
                ) / (label_std * fake_std * tf.cast(self.batch_size, tf.float32))
                real_corr_sg = tf.stop_gradient(self._real_feature_label_corr)
                sign_loss = tf.reduce_mean(
                    tf.nn.relu(-fake_corr * real_corr_sg)
                )
            else:
                sign_loss = 0.0

            unconditional_marginal_loss = tf.constant(0.0)
            if hasattr(self, '_real_feature_marginals'):
                fake_marginals_unconditional = tf.reduce_mean(fake_data, axis=0)
                unconditional_marginal_loss = tf.reduce_mean(
                    tf.abs(fake_marginals_unconditional - self._real_feature_marginals)
                )

            c3_mmd_loss = tf.constant(0.0, dtype=tf.float32)
            c3_utility_loss = tf.constant(0.0, dtype=tf.float32)
            if self.semi_supervised_method == 'c3_match':
                c3_mmd_loss = self._c3_conditional_mmd(fake_data, gen_labels)
                _, teacher_fake_logits = self.c3_teacher(fake_data, training=False)
                c3_utility_loss = tf.reduce_mean(
                    keras.losses.sparse_categorical_crossentropy(
                        gen_labels, teacher_fake_logits, from_logits=True
                    )
                )

            g_loss = (1.0 * g_loss_wgan +
                     2.0 * g_loss_cls +
                     5.0 * marginal_loss +
                     3.0 * sign_loss +
                     0.5 * correlation_loss +
                     2.0 * unconditional_marginal_loss +
                     0.02 * entropy_penalty +
                     self.c3_mmd_weight * c3_mmd_loss +
                     self.c3_generator_utility_weight * c3_utility_loss)
            g_loss = tf.clip_by_value(g_loss, -10000.0, 10000.0)
            g_loss = tf.debugging.check_numerics(g_loss, "Generator loss is NaN or Inf")
        gen_grads = gen_tape.gradient(g_loss, self.generator.trainable_variables)
        gen_grads = [tf.clip_by_norm(g, 1.0) if g is not None else g for g in gen_grads]
        self.gen_optimizer.apply_gradients(
            [(g, v) for g, v in zip(gen_grads, self.generator.trainable_variables) if g is not None]
        )
        return {
            'g_loss': g_loss, 'entropy': gen_entropy, 'g_cls_loss': g_loss_cls,
            'c3_mmd_loss': c3_mmd_loss,
            'c3_utility_loss': c3_utility_loss,
        }
    def _apply_tabular_augmentation(self, data: tf.Tensor, strength: float) -> tf.Tensor:
        if strength <= 0.0:
            return data

        noise_scale = tf.cast(self.noise * strength, tf.float32)
        noise = tf.random.uniform(tf.shape(data), minval=-1.0, maxval=1.0, dtype=tf.float32)
        noisy = data + noise * self._cat_noise_mask * noise_scale

        result_blocks = []
        col_idx = 0
        for col_info in self.metadata['details']:
            n = col_info['n']

            if col_info['type'] == 'category':
                block = noisy[:, col_idx:col_idx + n]
                block = tf.nn.relu(block)
                block_sum = tf.reduce_sum(block, axis=1, keepdims=True) + 1e-8
                block = block / block_sum
                result_blocks.append(block)
                col_idx += n
            else:
                scalar = noisy[:, col_idx:col_idx + 1]
                scalar = tf.clip_by_value(scalar, -1.0, 1.0)

                if n > 0:
                    mix = noisy[:, col_idx + 1:col_idx + 1 + n]
                    mix = tf.clip_by_value(mix, 0.0, 1.0)
                    mix = mix / (tf.reduce_sum(mix, axis=1, keepdims=True) + 1e-8)
                    result_blocks.append(tf.concat([scalar, mix], axis=1))
                else:
                    result_blocks.append(scalar)

                col_idx += 1 + n

        return tf.concat(result_blocks, axis=1)
    def _build_labeled_training_dataset(
        self, data_labeled: np.ndarray, labels_labeled: np.ndarray
    ) -> tf.data.Dataset:
        dataset = tf.data.Dataset.from_tensor_slices(
            (data_labeled, labels_labeled)
        )
        dataset = dataset.shuffle(
            min(1000, len(data_labeled)), seed=42
        )
        if (
            self.semi_supervised_method == 'c3_match'
            and self.c3_fixed_step_budget
        ):
            dataset = dataset.repeat()
        return dataset.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)

    def _get_semi_supervised_dataset(
        self,
        epoch: int,
        base_dataset: tf.data.Dataset,
        data_labeled: np.ndarray,
        labels_labeled: np.ndarray
    ) -> tf.data.Dataset:
        if self.semi_supervised_method == 'none':
            return base_dataset

        if self.semi_supervised_method not in (
            'pseudo_labeling', 'fixmatch', 'flexmatch', 'c3_match'
        ):
            logger.warning(
                f"Semi-supervised method '{self.semi_supervised_method}' not implemented. Using base dataset."
            )
            return base_dataset

        if not hasattr(self, 'data_unlabeled') or self.data_unlabeled is None or len(self.data_unlabeled) == 0:
            return base_dataset

        if self.semi_supervised_method in ('flexmatch', 'c3_match'):
            return base_dataset

        if epoch < self.pseudo_label_start_epoch or epoch % self.pseudo_label_interval != 0:
            return base_dataset

        if self.semi_supervised_method == 'pseudo_labeling':
            logger.info(f"\n[EPOCH {epoch}] Generating pseudo-labels for unlabeled data...")
            pseudo_data, pseudo_labels_arr, n_high_conf = self._generate_pseudo_labels(
                self.pseudo_label_confidence
            )
        else:
            logger.info(f"\n[EPOCH {epoch}] Generating FixMatch pseudo-labels for unlabeled data...")
            pseudo_data, pseudo_labels_arr, n_high_conf = self._generate_fixmatch_pseudo_labels(
                self.pseudo_label_confidence
            )

        if n_high_conf <= 0:
            logger.warning("  No high-confidence pseudo-labels found, continuing with original dataset")
            return base_dataset

        data_combined = np.concatenate([data_labeled, pseudo_data], axis=0)
        labels_combined = np.concatenate([labels_labeled, pseudo_labels_arr], axis=0)

        logger.info(
            f"▸ Augmented training set: {len(data_labeled)} labeled + {n_high_conf} pseudo = {len(data_combined)} total"
        )

        dataset_augmented = tf.data.Dataset.from_tensor_slices((data_combined, labels_combined))
        dataset_augmented = dataset_augmented.shuffle(
            min(1000, len(data_combined)), seed=42
        ).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)

        return dataset_augmented

    def fit(self, data: pd.DataFrame) -> None:
        logger.info(f"Training with {len(data)} samples")
        logger.info(f"▸ Semi-supervised method: {self.semi_supervised_method}")
        if not HAS_TGAN:
            logger.error("Requires: pip install tgan")
            return
        self.preprocessor = LabelAwarePreprocessor(
            label_column=self.label_column,
            continuous_columns=self.continuous_columns,
            num_modes=self.num_modes
        )
        self.preprocessor.fit(data)
        data_t, labels = self.preprocessor.transform(data)
        self.metadata = self.preprocessor.metadata
        self.metadata['z_dim'] = int(self.z_dim)
        self.metadata['num_gen_feature'] = int(self.num_gen_feature)
        self.metadata['semi_supervised_method'] = self.semi_supervised_method
        self.metadata['pseudo_label_confidence'] = float(self.pseudo_label_confidence)
        self.metadata['pseudo_label_interval'] = int(self.pseudo_label_interval)
        self.metadata['pseudo_label_start_epoch'] = int(self.pseudo_label_start_epoch)
        self.metadata['flexmatch_base_threshold'] = float(self.flexmatch_base_threshold)
        self.metadata['flexmatch_warmup_epochs'] = int(self.flexmatch_warmup_epochs)
        self.metadata['flexmatch_min_threshold_scale'] = float(self.flexmatch_min_threshold_scale)
        self.metadata['flexmatch_ema_momentum'] = float(self.flexmatch_ema_momentum)
        self.metadata['flexmatch_unsup_weight'] = float(self.flexmatch_unsup_weight)
        self.metadata['c3_ema_momentum'] = float(self.c3_ema_momentum)
        self.metadata['c3_teacher_blend'] = float(self.c3_teacher_blend)
        self.metadata['c3_fixed_step_budget'] = self.c3_fixed_step_budget
        self.metadata['c3_step_budget_ratio'] = self.c3_step_budget_ratio
        self.metadata['c3_unsup_weight'] = float(self.c3_unsup_weight)
        self.metadata['c3_confidence_center'] = float(self.c3_confidence_center)
        self.metadata['c3_confidence_temperature'] = float(self.c3_confidence_temperature)
        self.metadata['c3_disagreement_temperature'] = float(self.c3_disagreement_temperature)
        self.metadata['c3_temporal_momentum'] = float(self.c3_temporal_momentum)
        self.metadata['c3_auc_weight'] = float(self.c3_auc_weight)
        self.metadata['c3_f1_weight'] = float(self.c3_f1_weight)
        self.metadata['c3_mmd_weight'] = float(self.c3_mmd_weight)
        self.metadata['c3_generator_utility_weight'] = float(
            self.c3_generator_utility_weight
        )
        num_cols = self.metadata['num_features']
        self.data_array = np.concatenate([
            data_t[f'f{i:02d}'] for i in range(num_cols)
        ], axis=1).astype(np.float32)

        labeled_mask = (labels != -1)
        labels_labeled = labels[labeled_mask]
        data_labeled = self.data_array[labeled_mask]
        unlabeled_mask = (labels == -1)
        data_unlabeled = self.data_array[unlabeled_mask]
        self.data_unlabeled = data_unlabeled
        self.data_unlabeled_tf = tf.constant(data_unlabeled, dtype=tf.float32)
        self.pseudo_labels = None
        n_unlabeled = np.sum(~labeled_mask)
        logger.info(f"▸ Semi-supervised learning: {len(labels_labeled)} labeled, {n_unlabeled} unlabeled samples")
        unique_labels, label_counts = np.unique(labels_labeled, return_counts=True)
        self.label_distribution = dict(zip(unique_labels, label_counts / len(labels_labeled)))
        self.label_ratio_class_1 = self.label_distribution.get(1, 0.5)
        logger.info(f"Real label distribution (labeled only): Class 0={1-self.label_ratio_class_1:.2%}, Class 1={self.label_ratio_class_1:.2%}")
        self._initialize_flexmatch_state()
        self._labeled_mask = tf.constant(labeled_mask, dtype=tf.bool)
        self._real_feature_marginals_per_class = {}
        for class_id in [0, 1]:
            class_mask = (labels_labeled == class_id)
            if np.any(class_mask):
                class_data = data_labeled[class_mask]
                self._real_feature_marginals_per_class[class_id] = tf.constant(
                    np.mean(class_data, axis=0, keepdims=True).astype(np.float32),
                    dtype=tf.float32
                )
                logger.info(f"Class {class_id} feature marginals: {class_data.shape[0]} samples")
        self._real_feature_marginals = tf.constant(
            np.mean(self.data_array, axis=0, keepdims=True).astype(np.float32),
            dtype=tf.float32
        )
        logger.info(f"Real feature marginals computed for {self.data_array.shape[1]} features")
        real_labels_float = labels_labeled.astype(np.float32)
        real_centered = data_labeled - np.mean(data_labeled, axis=0, keepdims=False)
        label_centered = real_labels_float - np.mean(real_labels_float)
        numer = np.dot(label_centered, real_centered)
        denom = (np.std(real_labels_float) * np.std(data_labeled, axis=0) * len(real_labels_float)) + 1e-8
        self._real_feature_label_corr = tf.constant(
            (numer / denom).astype(np.float32), dtype=tf.float32
        )
        logger.info(f"✓ Real feature-label correlations precomputed (shape: {self._real_feature_label_corr.shape})")
        self._cat_noise_mask = self._build_category_noise_mask()
        self._feature_wd_weights = tf.Variable(
            tf.ones([1, self.data_array.shape[1]], dtype=tf.float32),
            trainable=False,
            name='feature_wd_weights'
        )
        dataset = self._build_labeled_training_dataset(
            data_labeled, labels_labeled
        )
        logger.info(f"✓ Training dataset: {len(data_labeled)} labeled samples, batch_size={self.batch_size}")
        self.generator = TransformerGenerator(self.metadata, self.batch_size, self.z_dim, self.num_gen_feature)
        self.discriminator = TGANDiscriminator(
            self.num_dis_layers, self.num_dis_hidden, self.l2norm,
            n_kernel=self.n_kernel, kernel_dim=self.kernel_dim
        )
        dummy_z = tf.random.normal([self.batch_size, self.z_dim])
        dummy_labels = tf.zeros([self.batch_size], dtype=tf.int32)
        _ = self.generator(dummy_z, labels=dummy_labels, training=True)
        dummy_data = tf.zeros([self.batch_size, self.data_array.shape[1]], dtype=tf.float32)
        _ = self.discriminator(dummy_data, training=True)
        self.gen_optimizer = self._get_gen_optimizer()
        original_lr = self.learning_rate
        self.learning_rate = original_lr * 0.5
        self.disc_optimizer = self._get_disc_optimizer()
        self.learning_rate = original_lr
        self.disc_optimizer.build(self.discriminator.trainable_variables)
        if self.semi_supervised_method == 'c3_match':
            self._fit_c3_tabular_teacher(
                data_labeled, labels_labeled, data_unlabeled
            )
            self._initialize_c3_distribution_targets(
                data_labeled, labels_labeled, data_unlabeled
            )
            self._initialize_c3_neural_teacher(dummy_data)
            logger.info(
                'C3-Match initialized: calibrated CatBoost + EMA neural teacher'
            )
        logger.info(f"Generator: {len(self.generator.trainable_variables)} vars")
        logger.info(f"Discriminator: {len(self.discriminator.trainable_variables)} vars")
        initial_lr_gen = self.learning_rate
        initial_lr_disc = self.learning_rate * 0.5
        wd_patience = 50
        wd_plateau_epochs = 0
        instability_epochs = 0
        lr_decay_factor = 0.95
        lr_decay_interval = 30
        history = None
        if self.save_diagnostics:
            history = {
                'g_loss': [], 'd_loss': [], 'cls_loss': [], 'g_cls_loss': [],
                'entropy': [], 'kl_div': [], 'w_distance': [], 'gp': []
            }
        base_steps_per_epoch = max(
            1, self.steps_per_epoch or (len(data) // self.batch_size)
        )
        steps_per_epoch = base_steps_per_epoch
        if self.semi_supervised_method == 'c3_match' and self.c3_fixed_step_budget:
            steps_per_epoch = max(
                1, int(np.ceil(base_steps_per_epoch * self.c3_step_budget_ratio))
            )
            logger.info(
                "C3 adaptive step budget: %s/%s updates per epoch (ratio=%.2f)",
                steps_per_epoch, base_steps_per_epoch, self.c3_step_budget_ratio,
            )
        for epoch in range(self.max_epoch):
            if epoch > 0 and epoch % lr_decay_interval == 0:
                current_lr_gen = float(self.gen_optimizer.learning_rate.numpy())
                current_lr_disc = float(self.disc_optimizer.learning_rate.numpy())
                new_lr_gen = current_lr_gen * lr_decay_factor
                new_lr_disc = current_lr_disc * lr_decay_factor
                self.gen_optimizer.learning_rate.assign(new_lr_gen)
                self.disc_optimizer.learning_rate.assign(new_lr_disc)
                logger.info(f"  [Epoch {epoch}] LR Decay: Gen {current_lr_gen:.2e}→{new_lr_gen:.2e} (0.95x), N_CRITIC={epoch_n_critic}")
            epoch_n_critic = 1

            dataset_to_use = self._get_semi_supervised_dataset(
                epoch=epoch,
                base_dataset=dataset,
                data_labeled=data_labeled,
                labels_labeled=labels_labeled
            )

            self.generator._epoch_counter.assign(epoch)
            if self.semi_supervised_method == 'flexmatch':
                self._flexmatch_epoch.assign(epoch)
            self.generator._epoch_counter.assign(epoch)
            g_losses, d_losses, cls_losses, ssl_losses, g_cls_losses, ents, w_distances, gps = [], [], [], [], [], [], [], []
            for step, (batch_data, batch_labels) in enumerate(dataset_to_use):
                if step >= steps_per_epoch:
                    break
                if tf.shape(batch_data)[0] != self.batch_size:
                    continue
                for _ in range(epoch_n_critic):
                    d_metrics = self._train_discriminator_step(batch_data, batch_labels)
                    d_losses.append(float(d_metrics['d_loss']))
                    cls_losses.append(float(d_metrics['cls_loss']))
                    w_distances.append(float(d_metrics['w_distance']))
                    gps.append(float(d_metrics['gp']))
                    ssl_metric = (
                        d_metrics['c3_loss']
                        if self.semi_supervised_method == 'c3_match'
                        else d_metrics['flexmatch_loss']
                    )
                    ssl_losses.append(float(ssl_metric))
                gen_labels_balanced = self._create_balanced_labels()
                g_metrics = self._train_generator_step_with_label(
                    batch_data,
                    gen_labels_balanced
                )
                g_losses.append(float(g_metrics['g_loss']))
                g_cls_losses.append(float(g_metrics['g_cls_loss']))
                ents.append(float(g_metrics['entropy']))
            avg_g = float(np.mean(g_losses)) if g_losses else 0.0
            avg_d = float(np.mean(d_losses)) if d_losses else 0.0
            avg_cls = float(np.mean(cls_losses)) if cls_losses else 0.0
            avg_g_cls = float(np.mean(g_cls_losses)) if g_cls_losses else 0.0
            avg_ent = float(np.mean(ents)) if ents else 0.0
            avg_wd = float(np.mean(w_distances)) if w_distances else 0.0
            avg_ssl = float(np.mean(ssl_losses)) if ssl_losses else 0.0
            avg_gp = float(np.mean(gps)) if gps else 0.0
            if history is not None:
                history['g_loss'].append(avg_g)
                history['d_loss'].append(avg_d)
                history['cls_loss'].append(avg_cls)
                history['g_cls_loss'].append(avg_g_cls)
                history['entropy'].append(avg_ent)
                history['w_distance'].append(avg_wd)
                history['gp'].append(avg_gp)
            if history is not None:
                try:
                    n_samples = min(256, len(self.data_array))
                    sample_z = tf.random.normal([n_samples, self.z_dim])
                    n1 = int(n_samples * self.label_ratio_class_1)
                    sample_labels = tf.concat([
                        tf.ones([n1], dtype=tf.int32),
                        tf.zeros([n_samples - n1], dtype=tf.int32)
                    ], axis=0)
                    sample_outputs, _ = self.generator(sample_z, labels=sample_labels, training=False)
                    real_indices = np.random.choice(len(self.data_array), n_samples, replace=False)
                    real_sample = tf.constant(self.data_array[real_indices], dtype=tf.float32)
                    kl_diagnostic = _compute_kl_numpy(
                        real_sample.numpy(),
                        tf.concat(sample_outputs, axis=1).numpy()[:n_samples],
                        self.metadata['details']
                    )
                    if np.isnan(kl_diagnostic) or np.isinf(kl_diagnostic):
                        kl_diagnostic = 0.0
                except Exception as e:
                    logger.warning(f"Failed to compute KL_DIV diagnostic: {e}")
                    kl_diagnostic = 0.0
                history['kl_div'].append(kl_diagnostic)

            if (epoch + 1) == 1 or (epoch + 1) % self.log_interval == 0 or (epoch + 1) == self.max_epoch:
                logger.info(f"Epoch {epoch+1:3d} | G:{avg_g:7.4f} | Cls:{avg_g_cls:6.4f} | "
                           f"D:{avg_d:8.4f} | WD:{avg_wd:7.4f}{'⬇️' if avg_wd < 0 else '⬆️'} | GP:{avg_gp:6.4f} | Ent:{avg_ent:6.4f}")

            if avg_gp > 5.0:
                logger.warning(f"  ⚠️ GP HIGH ({avg_gp:.2f}) - gradients not regularized")
            if avg_gp > 50.0:
                logger.critical(f"  🔥 GP CRITICAL ({avg_gp:.2f}) - INSTABILITY DETECTED")
            if abs(avg_wd) > 50.0:
                logger.critical(f"  🔥 WD DIVERGING ({avg_wd:.2f}) - TRAINING UNSTABLE")
            has_non_finite_loss = (
                not np.isfinite(avg_g)
                or not np.isfinite(avg_d)
                or not np.isfinite(avg_gp)
            )
            instability_epochs = instability_epochs + 1 if avg_g > 50.0 else 0
            if self.abort_on_instability and (
                has_non_finite_loss or instability_epochs >= 3
            ):
                raise RuntimeError(
                    "Training became unstable; stopping this Optuna trial early."
                )

            if avg_g > 50.0:
                logger.critical(f"  🔥 G_LOSS EXPLODING ({avg_g:.2f}) - COLLAPSE IMMINENT")
            if self.epoch_callback is not None:
                self.epoch_callback(epoch + 1, self.max_epoch)

            if (epoch + 1) % 20 == 0:
                try:
                    wd_score = self._compute_wasserstein_metric()
                    logger.info(f"  WD score at epoch {epoch+1}: {wd_score:.4f} (best: {self.best_wd:.4f})")
                    if wd_score < self.best_wd * 0.99:
                        self.best_wd = wd_score
                        wd_plateau_epochs = 0
                        if self.save_checkpoints:
                            self._save_checkpoint('best_wd_model')
                            logger.info(f"  ✓ Saved best model (WD={wd_score:.4f})")
                    else:
                        wd_plateau_epochs += 1
                        logger.warning(f"  ⚠️ WD plateau: {wd_plateau_epochs}/{wd_patience} epochs without {1.0}% improvement")
                        if wd_plateau_epochs >= wd_patience:
                            logger.critical(f"  🛑 EARLY STOPPING: WD plateaued for {wd_patience} epochs (best={self.best_wd:.4f})")
                            break
                    logger.info(f"  Updating feature weights for weighted marginal loss...")
                    new_weights = self._compute_feature_weights_numpy()
                    if self._feature_wd_weights is not None:
                        old_weights = self._feature_wd_weights.numpy()
                        ema_weights = 0.3 * old_weights + 0.7 * new_weights
                        self._feature_wd_weights.assign(ema_weights)
                    else:
                        self._feature_wd_weights.assign(new_weights)
                    log_weights = self._feature_wd_weights.numpy()
                    logger.info(f"  Feature weights (EMA): min={np.min(log_weights):.3f}, "
                               f"max={np.max(log_weights):.3f}, "
                               f"mean={np.mean(log_weights):.3f}")
                except Exception as e:
                    logger.warning(f"Failed to compute WD for early stopping: {e}")
            if self.save_checkpoints and (epoch + 1) % 10 == 0:
                self._save_checkpoint(f"epoch_{epoch+1}")
        logger.info("Training complete!")
        if history is not None:
            self._save_history(history)
            self._plot_losses(history)

    def _generate_pseudo_labels(self, confidence_threshold: float = 0.8) -> Tuple[np.ndarray, np.ndarray, int]:
        disc_rf, disc_cls = self.discriminator(self.data_unlabeled_tf, training=False)
        probs = tf.nn.softmax(disc_cls, axis=1)
        confidence = tf.reduce_max(probs, axis=1)
        pseudo_class = tf.argmax(disc_cls, axis=1)
        high_conf_mask = confidence >= confidence_threshold
        high_conf_indices = tf.where(high_conf_mask)[:, 0]
        pseudo_labeled_data = tf.gather(self.data_unlabeled_tf, high_conf_indices).numpy()
        pseudo_labels = tf.gather(pseudo_class, high_conf_indices).numpy().astype(np.int32)
        n_high_conf = len(pseudo_labels)
        logger.info(f"▸ Pseudo-labeling: {n_high_conf}/{len(self.data_unlabeled)} unlabeled samples "
                   f"with confidence ≥ {confidence_threshold:.2f}")
        if n_high_conf > 0:
            unique, counts = np.unique(pseudo_labels, return_counts=True)
            for lbl, cnt in zip(unique, counts):
                pct = cnt / n_high_conf * 100
                logger.info(f"  Pseudo-class {lbl}: {cnt} samples ({pct:.1f}%)")
        return pseudo_labeled_data, pseudo_labels, n_high_conf
    def _generate_fixmatch_pseudo_labels(self, confidence_threshold: float = 0.8) -> Tuple[np.ndarray, np.ndarray, int]:
        if not hasattr(self, 'data_unlabeled') or self.data_unlabeled is None or len(self.data_unlabeled) == 0:
            return (
                np.empty((0, self.data_array.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                0
            )

        weak = self._apply_tabular_augmentation(self.data_unlabeled_tf, self.fixmatch_weak_strength)
        strong = self._apply_tabular_augmentation(self.data_unlabeled_tf, self.fixmatch_strong_strength)

        _, disc_cls = self.discriminator(weak, training=False)
        probs = tf.nn.softmax(disc_cls, axis=1)
        confidence = tf.reduce_max(probs, axis=1)
        pseudo_class = tf.argmax(disc_cls, axis=1)

        high_conf_mask = confidence >= confidence_threshold
        high_conf_indices = tf.where(high_conf_mask)[:, 0]

        pseudo_labeled_data = tf.gather(strong, high_conf_indices).numpy()
        pseudo_labels = tf.gather(pseudo_class, high_conf_indices).numpy().astype(np.int32)

        n_high_conf = len(pseudo_labels)

        logger.info(
            f"▸ FixMatch: {n_high_conf}/{len(self.data_unlabeled)} unlabeled samples "
            f"with confidence ≥ {confidence_threshold:.2f}"
        )

        if n_high_conf > 0:
            unique, counts = np.unique(pseudo_labels, return_counts=True)
            for lbl, cnt in zip(unique, counts):
                pct = cnt / n_high_conf * 100
                logger.info(f"  Pseudo-class {lbl}: {cnt} samples ({pct:.1f}%)")

        return pseudo_labeled_data, pseudo_labels, n_high_conf

    def _compute_wasserstein_metric(self) -> float:
        n_samples = min(500, len(self.data_array))
        n_batches = int(np.ceil(n_samples / self.batch_size))
        all_fake_outputs = []
        for _ in range(n_batches):
            batch_z = tf.random.normal([self.batch_size, self.z_dim])
            batch_labels = tf.constant(np.random.randint(0, 2, self.batch_size), dtype=tf.int32)
            batch_outputs, _ = self.generator(batch_z, labels=batch_labels, training=False)
            batch_fake = tf.concat(batch_outputs, axis=1).numpy()
            all_fake_outputs.append(batch_fake)
        fake_data = np.vstack(all_fake_outputs)[:n_samples]
        real_indices = np.random.choice(len(self.data_array), min(n_samples, len(self.data_array)), replace=False)
        real_data = self.data_array[real_indices]
        wd_distances = []
        for col_idx in range(min(fake_data.shape[1], real_data.shape[1])):
            real_col = np.sort(real_data[:, col_idx].flatten())
            fake_col = np.sort(fake_data[:, col_idx].flatten())
            if len(real_col) == len(fake_col):
                wd = np.mean(np.abs(real_col - fake_col))
            else:
                min_len = min(len(real_col), len(fake_col))
                wd = np.mean(np.abs(real_col[:min_len] - fake_col[:min_len]))
            wd_distances.append(wd)
        return np.mean(wd_distances) if wd_distances else float('inf')
    def _compute_feature_weights_numpy(self) -> np.ndarray:
        n_samples = min(500, len(self.data_array))
        n_batches = int(np.ceil(n_samples / self.batch_size))
        all_fake_outputs = []
        for _ in range(n_batches):
            batch_z = tf.random.normal([self.batch_size, self.z_dim])
            batch_labels = tf.constant(np.random.randint(0, 2, self.batch_size), dtype=tf.int32)
            batch_outputs, _ = self.generator(batch_z, labels=batch_labels, training=False)
            batch_fake = tf.concat(batch_outputs, axis=1).numpy()
            all_fake_outputs.append(batch_fake)
        fake_data = np.vstack(all_fake_outputs)[:n_samples]
        real_indices = np.random.choice(len(self.data_array), min(n_samples, len(self.data_array)), replace=False)
        real_data = self.data_array[real_indices]
        wd_per_feature = []
        for col_idx in range(min(fake_data.shape[1], real_data.shape[1])):
            real_col = np.sort(real_data[:, col_idx].flatten())
            fake_col = np.sort(fake_data[:, col_idx].flatten())
            min_len = min(len(real_col), len(fake_col))
            wd = np.mean(np.abs(real_col[:min_len] - fake_col[:min_len]))
            wd_per_feature.append(wd)
        wd_array = np.array(wd_per_feature, dtype=np.float32)
        weights = np.sqrt(wd_array + 0.01)
        weights = weights / (np.mean(weights) + 1e-8)
        weights = np.clip(weights, 0.5, 3.0)
        return weights.reshape(1, -1).astype(np.float32)

    def _compute_feature_weights(self) -> tf.Tensor:
        weights_np = self._compute_feature_weights_numpy()
        return tf.constant(weights_np, dtype=tf.float32)

    @tf.function
    def _compute_correlation_loss(self, fake_data: tf.Tensor, real_data_batch: tf.Tensor) -> tf.Tensor:
        scalar_indices = []
        col_idx = 0
        for col_info in self.metadata['details']:
            if col_info['type'] == 'value':
                scalar_indices.append(col_idx)
                col_idx += 1 + col_info['n']
            else:
                col_idx += col_info['n']
        if not scalar_indices:
            return tf.constant(0.0)
        scalar_idx_tf = tf.constant(scalar_indices, dtype=tf.int32)
        fake_scalars = tf.gather(fake_data, scalar_idx_tf, axis=1)
        real_scalars = tf.gather(tf.cast(real_data_batch, tf.float32), scalar_idx_tf, axis=1)
        batch_size = tf.cast(tf.shape(fake_data)[0], tf.float32)
        fake_centered = fake_scalars - tf.reduce_mean(fake_scalars, axis=0, keepdims=True)
        real_centered = real_scalars - tf.reduce_mean(real_scalars, axis=0, keepdims=True)
        fake_cov = tf.matmul(fake_centered, fake_centered, transpose_a=True) / (batch_size + 1e-8)
        real_cov = tf.matmul(real_centered, real_centered, transpose_a=True) / (batch_size + 1e-8)
        fake_diag = tf.sqrt(tf.linalg.diag_part(fake_cov) + 1e-8)
        real_diag = tf.sqrt(tf.linalg.diag_part(real_cov) + 1e-8)
        fake_corr = fake_cov / (fake_diag[:, tf.newaxis] * fake_diag[tf.newaxis, :] + 1e-8)
        real_corr = real_cov / (real_diag[:, tf.newaxis] * real_diag[tf.newaxis, :] + 1e-8)

        return tf.reduce_mean(tf.abs(fake_corr - real_corr))

    def _save_checkpoint(self, name: str):
        path = os.path.join(self.model_dir, name)
        os.makedirs(path, exist_ok=True)
        self.generator.save(os.path.join(path, 'generator.keras'))
        self.discriminator.save(os.path.join(path, 'discriminator.keras'))
        if self.preprocessor is not None:
            preprocessor_path = os.path.join(path, 'preprocessor.pkl')
            with open(preprocessor_path, 'wb') as f:
                pickle.dump(self.preprocessor, f)
            logger.info(f"Preprocessor saved: {preprocessor_path}")
        logger.info(f"Checkpoint: {path}")

    def _save_history(self, history: Dict):
        path = os.path.join(self.log_dir, 'history.json')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(history, f, indent=2)
        logger.info(f"History: {path}")

    def _plot_losses(self, history: Dict):
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        axes[0, 0].plot(history['g_loss'], label='Generator')
        axes[0, 0].plot(history['d_loss'], label='Discriminator (Critic)')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('GAN Losses (WGAN-GP)')
        axes[0, 0].legend()
        axes[0, 0].grid()

        axes[0, 1].plot(history['cls_loss'], label='D cls loss (real)')
        axes[0, 1].plot(history['g_cls_loss'], label='G cls loss (fake)')
        axes[0, 1].axhline(y=0.693, color='r', linestyle='--', alpha=0.5, label='chance (ln2)')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Classification Losses')
        axes[0, 1].legend()
        axes[0, 1].grid()

        axes[0, 2].plot(history['w_distance'], label='Wasserstein Distance', color='green')
        axes[0, 2].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('W-Distance')
        axes[0, 2].set_title('Wasserstein Distance (WGAN Metric)')
        axes[0, 2].legend()
        axes[0, 2].grid()

        axes[1, 0].plot(history['entropy'], label='Entropy')
        axes[1, 0].axhline(y=0.7, color='orange', linestyle='--', alpha=0.5, label='target mínimo')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Entropia')
        axes[1, 0].set_title('Generator Entropy')
        axes[1, 0].legend()
        axes[1, 0].grid()

        axes[1, 1].plot(history['gp'], label='Gradient Penalty', color='purple')
        axes[1, 1].axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='target (≈1)')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('GP Loss')
        axes[1, 1].set_title('Gradient Penalty (WGAN-GP Regularizer)')
        axes[1, 1].legend()
        axes[1, 1].grid()

        axes[1, 2].plot(history['kl_div'], label='KL Divergence (Diagnostic)', color='brown')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('KL Divergence')
        axes[1, 2].set_title('Real vs Fake Distribution Divergence')
        axes[1, 2].legend()
        axes[1, 2].grid()

        path = os.path.join(self.output, 'losses.png')
        plt.tight_layout()
        plt.savefig(path, dpi=100)
        plt.close()
        logger.info(f"Plot: {path}")

    def sample(self, num_samples: int, label: Optional[int] = None) -> pd.DataFrame:
        if self.generator is None:
            raise ValueError("Train model first")
        if label is not None:
            logger.info(f"Generating {num_samples} samples (label={label})")
        else:
            logger.info(f"Generating {num_samples} samples (respecting real class distribution: class 1={self.label_ratio_class_1:.1%})")
        samples = []
        sample_labels = []
        if self.generator and hasattr(self.generator, 'z_project'):
            try:
                test_z = tf.random.normal([1, self.z_dim])
                _ = self.generator.z_project(test_z)
            except (ValueError, TypeError) as e:
                if 'expected axis -1' in str(e) and self.metadata:
                    recovered_z_dim = self.metadata.get('z_dim', self.z_dim)
                    if recovered_z_dim != self.z_dim:
                        logger.warning(f"Z_dim mismatch detected! Using {recovered_z_dim} instead of {self.z_dim}")
                        self.z_dim = recovered_z_dim
        n_batches = int(np.ceil(num_samples / self.batch_size))
        for _ in range(n_batches):
            z = tf.random.normal([self.batch_size, self.z_dim])
            if label is not None:
                labels_b = tf.fill([self.batch_size], label)
            else:
                random_vals = tf.random.uniform([self.batch_size])
                labels_b = tf.cast(random_vals < self.label_ratio_class_1, tf.int32)
            outputs, _ = self.generator(z, labels=labels_b, training=False)
            data = tf.concat(outputs, axis=1)
            samples.append(data.numpy())
            sample_labels.append(labels_b.numpy())
        samples = np.vstack(samples)[:num_samples]
        sample_labels = np.concatenate(sample_labels)[:num_samples]
        unique, counts = np.unique(sample_labels, return_counts=True)
        logger.info(f"✓ Generated label distribution: {dict(zip(unique, counts))}")
        for lbl in [0, 1]:
            pct = (sample_labels == lbl).sum() / len(sample_labels) * 100
            logger.info(f"  Class {lbl}: {(sample_labels == lbl).sum():4d} samples ({pct:5.1f}%)")
        if self.preprocessor and self.metadata:
            try:
                data_dict = {}
                col_idx = 0
                for i in range(self.metadata['num_features']):
                    col_info = self.metadata['details'][i]
                    if col_info['type'] == 'value':
                        n = col_info['n']
                        data_dict[f'f{i:02d}'] = samples[:, col_idx:col_idx + 1 + n]
                        col_idx += 1 + n
                    else:
                        n = col_info['n']
                        data_dict[f'f{i:02d}'] = samples[:, col_idx:col_idx + n]
                        col_idx += n
                df = self.preprocessor.reverse_transform(data_dict, labels=sample_labels)
            except Exception as e:
                logger.warning(f"Could not use preprocessor for reverse_transform: {e}")
                df = pd.DataFrame(samples)
                df['CKD progression'] = sample_labels
        else:
            logger.info("Preprocessor not available, returning raw generated features")
            df = pd.DataFrame(samples)
            df['CKD progression'] = sample_labels
        df = self._apply_moment_matching(df)
        return df

    def _apply_moment_matching(self, df: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, 'preprocessor') or self.preprocessor is None:
            return df
        if not hasattr(self, 'continuous_columns') or not self.continuous_columns:
            return df
        try:
            if hasattr(self.preprocessor, 'data') and self.preprocessor.data is not None:
                real_df = self.preprocessor.data
            else:
                logger.debug("No reference data available for moment matching")
                return df
            continuous_cols = self.continuous_columns
            if continuous_cols and isinstance(continuous_cols[0], str):
                cont_col_names = continuous_cols
            else:
                try:
                    cont_col_names = [
                        real_df.columns[i] for i in continuous_cols
                        if i < len(real_df.columns)
                    ]
                except (TypeError, IndexError):
                    logger.warning("Could not determine continuous column names")
                    return df
            for col in cont_col_names:
                if col not in df.columns or col not in real_df.columns:
                    continue
                try:
                    real_vals = real_df[col].dropna().astype(float).values
                    fake_vals = df[col].astype(float).values
                    if len(real_vals) < 2 or len(fake_vals) < 2:
                        continue
                    real_mean, real_std = real_vals.mean(), real_vals.std()
                    fake_mean, fake_std = fake_vals.mean(), fake_vals.std()
                    if fake_std < 1e-6:
                        df[col] = fake_vals + (real_mean - fake_mean)
                    else:
                        df[col] = (fake_vals - fake_mean) / fake_std * real_std + real_mean
                    df[col] = np.clip(df[col], real_vals.min(), real_vals.max())
                    df[col] = np.round(df[col], 2)
                    logger.debug(f"Moment matched {col}: "
                                f"mean {fake_mean:.2f}→{df[col].mean():.2f}, "
                                f"std {fake_std:.2f}→{df[col].std():.2f}")
                except Exception as e:
                    logger.warning(f"Moment matching failed for {col}: {e}")
                    continue
            return df
        except Exception as e:
            logger.warning(f"Moment matching error: {e}")
            return df

    def save(self, path: str, force: bool = False):
        if os.path.exists(path) and not force:
            logger.warning(f"Path exists: {path}")
            return
        os.makedirs(path, exist_ok=True)
        self.generator.save(os.path.join(path, 'generator.keras'))
        self.discriminator.save(os.path.join(path, 'discriminator.keras'))
        if self.preprocessor is not None:
            preprocessor_path = os.path.join(path, 'preprocessor.pkl')
            with open(preprocessor_path, 'wb') as f:
                pickle.dump(self.preprocessor, f)
            logger.info(f"Preprocessor saved: {preprocessor_path}")
        metadata_to_save = self.metadata.copy()
        if hasattr(self, 'label_column'):
            metadata_to_save['label_column'] = self.label_column
        if hasattr(self, 'label_ratio_class_1'):
            metadata_to_save['label_ratio_class_1'] = float(self.label_ratio_class_1)
        if hasattr(self, 'label_distribution'):
            metadata_to_save['label_distribution'] = {str(k): float(v) for k, v in self.label_distribution.items()}
        metadata_to_save['z_dim'] = int(self.z_dim)
        metadata_to_save['num_gen_feature'] = int(self.num_gen_feature)
        with open(os.path.join(path, 'metadata.json'), 'w') as f:
            json.dump(metadata_to_save, f)
        logger.info(f"Saved: {path}")

    @classmethod
    def load(cls, path: str) -> 'TGANModel':
        try:
            with open(os.path.join(path, 'metadata.json'), 'r') as f:
                metadata = json.load(f)
            _set_deserialization_metadata(metadata)
            z_dim = metadata.get('z_dim', 200)
            num_gen_feature = metadata.get('num_gen_feature', 200)
            instance = cls(continuous_columns=[], z_dim=z_dim, num_gen_feature=num_gen_feature)
            instance.metadata = metadata
            if 'label_column' in metadata:
                instance.label_column = metadata['label_column']
            else:
                logger.warning("label_column not found in metadata. This model may not be compatible.")
            if 'label_ratio_class_1' in metadata:
                instance.label_ratio_class_1 = metadata['label_ratio_class_1']
            else:
                instance.label_ratio_class_1 = 0.25
            if 'label_distribution' in metadata:
                instance.label_distribution = {
                    int(k): v for k, v in metadata['label_distribution'].items()
                }
            else:
                instance.label_distribution = {0: 0.75, 1: 0.25}
            preprocessor_path = os.path.join(path, 'preprocessor.pkl')
            if os.path.exists(preprocessor_path):
                try:
                    with open(preprocessor_path, 'rb') as f:
                        instance.preprocessor = pickle.load(f)
                    logger.info("✓ Preprocessor restored from pickle")
                except Exception as e:
                    logger.warning(f"Could not restore preprocessor from pickle: {e}")
                    instance.preprocessor = None
            else:
                logger.warning("preprocessor.pkl not found — reverse_transform will use fallback")
                instance.preprocessor = None
            instance.generator = keras.models.load_model(os.path.join(path, 'generator.keras'))
            instance.discriminator = keras.models.load_model(os.path.join(path, 'discriminator.keras'))
            logger.info(f"Loaded: {path}")
            logger.info(f"  Label ratio class 1: {instance.label_ratio_class_1:.2%}")
            return instance
        finally:
            _clear_deserialization_metadata()
