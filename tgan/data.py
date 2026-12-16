#!/usr/bin/env python

import logging
from typing import Dict, Optional, List, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class MultiModalNumberTransformer:
    def __init__(self, num_modes: int = 5):
        self.num_modes = num_modes

    def transform(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List, List]:
        if not (isinstance(data, np.ndarray) and len(data.shape) == 2 and data.shape[1] == 1):
            raise ValueError('data must be numpy.ndarray with shape (n, 1)')

        n_samples = data.shape[0]
        effective_modes = min(self.num_modes, max(2, n_samples // 30))
        if effective_modes < self.num_modes:
            logger.info(f"  Auto-reduced GMM modes: {self.num_modes} → {effective_modes} "
                        f"(n_samples={n_samples})")

        model = GaussianMixture(effective_modes, n_init=5, random_state=42)
        model.fit(data)

        self._effective_modes = effective_modes

        means = model.means_.reshape((1, effective_modes))
        stds = np.sqrt(model.covariances_).reshape((1, effective_modes))

        features = (data - means) / (2 * stds)
        probs = model.predict_proba(data)
        argmax = np.argmax(probs, axis=1)
        idx = np.arange(len(features))
        features = features[idx, argmax].reshape([-1, 1])
        features = np.clip(features, -0.99, 0.99)

        return features, probs, list(means.flat), list(stds.flat)

    def get_effective_modes(self) -> int:
        return getattr(self, '_effective_modes', self.num_modes)

    @staticmethod
    def inverse_transform(data: np.ndarray, info: Dict) -> np.ndarray:
        features = data[:, 0]
        probs = data[:, 1:]

        mean = np.asarray(info['means'])
        std = np.asarray(info['stds'])

        soft_mean = np.sum(probs * mean[np.newaxis, :], axis=1)
        soft_std = np.sum(probs * std[np.newaxis, :], axis=1)

        return features * 2 * soft_std + soft_mean


class Preprocessor:
    def __init__(self, metadata: Optional[Dict] = None,
                 continuous_columns: Optional[List[int]] = None,
                 num_modes: int = 5):
        self.continuous_columns = continuous_columns or []
        self.metadata = metadata
        self.num_modes = num_modes
        self.continuous_transformer = MultiModalNumberTransformer(num_modes=num_modes)
        self.categorical_encoders = {}
        self.columns = None

    def fit(self, data: pd.DataFrame):
        self.fit_transform(data, fitting=True)

    def transform(self, data: pd.DataFrame) -> Dict[str, np.ndarray]:
        return self.fit_transform(data, fitting=False)

    def fit_transform(self, data: pd.DataFrame, fitting: bool = True) -> Dict[str, np.ndarray]:
        data = data.copy()
        num_cols = data.shape[1]
        self.columns = data.columns
        data.columns = list(range(num_cols))

        transformed_data = {}
        details = []

        for col in self.continuous_columns:
            if data[col].isnull().any():
                data[col] = data[col].fillna(data[col].median())

        for col in data.columns:
            if col not in self.continuous_columns and data[col].isnull().any():
                data[col] = data[col].fillna(data[col].mode()[0])

        auto_categorical_cols = set()
        for i in self.continuous_columns:
            n_unique = data[i].nunique()
            if n_unique <= 10:
                logger.info(f"Auto-detected categorical: column {i} ({n_unique} unique values)")
                auto_categorical_cols.add(i)

        for i in data.columns:
            if i in self.continuous_columns and i not in auto_categorical_cols:
                corrected_col, transform_type = self._apply_skew_correction(data[i])
                column_data = corrected_col.values.reshape([-1, 1])
                features, probs, means, stds = self.continuous_transformer.transform(column_data)
                transformed_data['f%02d' % i] = np.concatenate((features, probs), axis=1)

                if fitting:
                    original_min = data[i].min()
                    original_max = data[i].max()
                    details.append({
                        'type': 'value',
                        'means': means,
                        'stds': stds,
                        'n': self.num_modes,
                        'transform': transform_type,
                        'original_min': float(original_min),
                        'original_max': float(original_max)
                    })

            else:
                column_data = data[i].astype(str).values

                if i not in self.categorical_encoders:
                    self.categorical_encoders[i] = LabelEncoder()

                encoder = self.categorical_encoders[i]
                if fitting:
                    features = encoder.fit_transform(column_data)
                else:
                    features = encoder.transform(column_data)

                n_classes = len(encoder.classes_)
                one_hot = np.eye(n_classes)[features]
                transformed_data['f%02d' % i] = one_hot

                if fitting:
                    mapping = encoder.classes_
                    details.append({
                        'type': 'category',
                        'mapping': mapping,
                        'n': len(mapping),
                    })

        if fitting:
            self.metadata = {
                'num_features': num_cols,
                'details': details
            }

            self.metadata['column_ranges'] = {}
            for i in data.columns:
                self.metadata['column_ranges'][f'f{i:02d}'] = {
                    'min': float(data[i].min()),
                    'max': float(data[i].max())
                }

        return transformed_data

    def reverse_transform(self, data: Dict[str, np.ndarray]) -> pd.DataFrame:
        table = []

        for i in range(self.metadata['num_features']):
            column_data = data['f%02d' % i]
            column_meta = self.metadata['details'][i]

            if column_meta['type'] == 'value':
                column = self.continuous_transformer.inverse_transform(column_data, column_meta)

                transform_type = column_meta.get('transform')
                if transform_type == 'log1p':
                    column = np.expm1(column)
                elif transform_type == 'sqrt':
                    column = np.square(column)

                original_min = column_meta.get('original_min')
                original_max = column_meta.get('original_max')
                if original_min is not None and original_max is not None:
                    column = np.clip(column, original_min, original_max)

            elif column_meta['type'] == 'category':
                col_idx = i
                encoder = self.categorical_encoders.get(col_idx, LabelEncoder())
                encoder.classes_ = column_meta['mapping']

                if column_data.ndim == 2:
                    category_indices = np.argmax(column_data, axis=1).astype(np.int32)
                else:
                    category_indices = np.round(column_data.ravel()).astype(np.int32)

                n_classes = len(column_meta['mapping'])
                category_indices = np.clip(category_indices, 0, n_classes - 1)

                column = encoder.inverse_transform(category_indices)
                try:
                    column = pd.to_numeric(column, errors='coerce')
                    column = np.round(column).astype(np.int32)
                except Exception:
                    pass

            table.append(column)

        result = pd.DataFrame(dict(enumerate(table)))
        result.columns = self.columns

        for i, col in enumerate(result.columns):
            col_key = f'f{i:02d}'
            col_meta = self.metadata['details'][i] if i < len(self.metadata['details']) else None

            if result[col].dtype in [np.float32, np.float64]:
                try:
                    if col_meta and col_meta['type'] == 'value':
                        if 'original_min' in col_meta and 'original_max' in col_meta:
                            result[col] = np.clip(
                                result[col],
                                col_meta['original_min'],
                                col_meta['original_max']
                            )
                        result[col] = np.round(result[col], 2)

                    else:
                        if 'column_ranges' in self.metadata and col_key in self.metadata['column_ranges']:
                            col_range = self.metadata['column_ranges'][col_key]
                            min_val = col_range['min']
                            max_val = col_range['max']
                        else:
                            min_val = np.floor(result[col].min())
                            max_val = np.ceil(result[col].max())

                        result[col] = np.round(result[col])
                        result[col] = np.clip(result[col], min_val, max_val).astype(np.int32)
                except (ValueError, TypeError):
                    pass

        return result

    @staticmethod
    def _apply_skew_correction(series: pd.Series, method: str = 'auto') -> Tuple[pd.Series, Optional[str]]:
        skewness = series.skew()
        minimum = series.min()

        if method == 'auto':
            if skewness > 1 and minimum > -1:
                return np.log1p(series), 'log1p'
            if skewness > 0.5 and minimum >= 0:
                return np.sqrt(series), 'sqrt'
            if skewness > 0.5 and minimum < 0:
                logger.info(
                    "Skipping skew correction for %s: minimum %.4f is "
                    "outside the sqrt/log1p domain.",
                    series.name,
                    minimum,
                )
            return series, None
        if method == 'log':
            if minimum <= -1:
                raise ValueError(
                    'log1p skew correction requires values greater than -1'
                )
            return np.log1p(series), 'log1p'
        if method == 'sqrt':
            if minimum < 0:
                raise ValueError(
                    'sqrt skew correction requires non-negative values'
                )
            return np.sqrt(series), 'sqrt'
        return series, None


class LabelAwarePreprocessor:
    def __init__(self, label_column: str, continuous_columns: Optional[List] = None, num_modes: int = 5):
        self.label_column = label_column
        self.continuous_columns = continuous_columns or []
        self.num_modes = num_modes
        self.data_transformer = None
        self.metadata = None
        self.categorical_encoders = {}

    def fit(self, data: pd.DataFrame):
        self.label_data = data[self.label_column].reset_index(drop=True)
        data_features = data.drop(columns=[self.label_column])

        if self.continuous_columns and isinstance(self.continuous_columns[0], str):
            continuous_indices = [data_features.columns.get_loc(col)
                                 for col in self.continuous_columns]
        else:
            continuous_indices = self.continuous_columns

        self.data_transformer = Preprocessor(
            continuous_columns=continuous_indices,
            num_modes=self.num_modes
        )
        self.data_transformer.fit(data_features)
        self.metadata = self.data_transformer.metadata
        self.data = data_features

        self.data_transformer.data = data_features

    def transform(self, data: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        labels = data[self.label_column].reset_index(drop=True)
        data_features = data.drop(columns=[self.label_column])

        labels_filled = labels.fillna(-1).astype(int)
        transformed_data = self.data_transformer.transform(data_features)

        return transformed_data, labels_filled

    def reverse_transform(self, data: Dict[str, np.ndarray],
                         labels: Optional[np.ndarray] = None) -> pd.DataFrame:
        df = self.data_transformer.reverse_transform(data)

        if labels is not None:
            if isinstance(labels, np.ndarray):
                labels = np.round(labels.flatten()).astype(np.int32)
                labels = np.clip(labels, 0, 1)
                labels = pd.Series(labels)

            df[self.label_column] = labels.reset_index(drop=True).astype(np.int32)

        if 'column_ranges' in self.metadata and 'details' in self.metadata:
            for i, col in enumerate(df.columns):
                if col == self.label_column:
                    continue

                col_key = f'f{i:02d}'
                col_meta = self.metadata['details'][i] if i < len(self.metadata['details']) else None

                if df[col].dtype in [np.float32, np.float64]:
                    try:
                        if col_meta and col_meta['type'] == 'value':
                            if 'original_min' in col_meta and 'original_max' in col_meta:
                                df[col] = np.clip(
                                    df[col],
                                    col_meta['original_min'],
                                    col_meta['original_max']
                                )
                            df[col] = np.round(df[col], 2)

                        else:
                            if col_key in self.metadata['column_ranges']:
                                col_range = self.metadata['column_ranges'][col_key]
                                min_val = col_range['min']
                                max_val = col_range['max']

                                df[col] = np.round(df[col])
                                df[col] = np.clip(df[col], min_val, max_val).astype(np.int32)
                    except (ValueError, TypeError):
                        pass

        return df
