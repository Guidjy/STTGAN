#!/usr/bin/env python

import logging
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

INPUT_FILE = "data/ckd/ckd_full.csv"
OUTPUT_DIR = "data/ckd"
TRAIN_OUTPUT = os.path.join(OUTPUT_DIR, "ckd_train.csv")
VALIDATION_OUTPUT = os.path.join(OUTPUT_DIR, "ckd_validation.csv")
TEST_OUTPUT = os.path.join(OUTPUT_DIR, "ckd_test.csv")
RANDOM_STATE = 42
TARGET_COLUMN = "CKD progression"

REQUIRED_COLUMNS = [
    "gender",
    "etiology of CKD",
    "CKD_stage",
    "urinary occult blood",
    "UPCR category",
    "hypertension",
    "prevalence of CVD",
    "diabetes",
    "use of RAASi",
    "use of CCB",
    "use of diuretics",
    TARGET_COLUMN,
    "BMI",
    "Hb",
    "Alb",
    "Cr",
    "UPCR",
]

NUMERIC_COLUMNS = ["BMI", "Hb", "Alb", "Cr", "UPCR"]


def clean_feature_types(df):
    clean_df = df.copy()
    clean_df = clean_df.replace(r"^\s*$", np.nan, regex=True)

    for column in NUMERIC_COLUMNS:
        if column in clean_df.columns:
            clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")

    return clean_df


def impute_features(train_df, validation_df, test_df, feature_columns):
    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    numeric_columns = [col for col in NUMERIC_COLUMNS if col in feature_columns]
    categorical_columns = [col for col in feature_columns if col not in numeric_columns]

    for column in numeric_columns:
        median = train_df[column].median()
        if pd.isna(median):
            median = 0.0
            logger.warning("%s nao possui valores observados; usando 0.0.", column)

        train_df[column] = train_df[column].fillna(median)
        validation_df[column] = validation_df[column].fillna(median)
        test_df[column] = test_df[column].fillna(median)
        logger.info("Imputacao numerica: %s = mediana do treino (%.4f)", column, median)

    for column in categorical_columns:
        train_df[column] = train_df[column].astype("object")
        validation_df[column] = validation_df[column].astype("object")
        test_df[column] = test_df[column].astype("object")

        observed_values = train_df[column].dropna()
        fill_value = observed_values.mode().iloc[0] if not observed_values.empty else "Unknown"

        train_df[column] = train_df[column].fillna(fill_value)
        validation_df[column] = validation_df[column].fillna(fill_value)
        test_df[column] = test_df[column].fillna(fill_value)
        logger.info("Imputacao categorica: %s = moda do treino (%s)", column, fill_value)

    return train_df, validation_df, test_df

def log_missing_values(df, feature_columns):
    missing_info = df[feature_columns].isna().sum()
    logger.info("Valores faltantes antes da imputacao:")
    if not missing_info.any():
        logger.info("    Nenhum valor faltante nos atributos.")
        return

    for column, count in missing_info[missing_info > 0].items():
        logger.info("    %s: %s (%.1f%%)", column, count, count / len(df) * 100)


def main():
    logger.info("=" * 70)
    logger.info("PRE-PROCESSAMENTO DO DATASET CKD SEM VAZAMENTO (70/10/20)")
    logger.info("=" * 70)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Arquivo nao encontrado: {INPUT_FILE}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(
        INPUT_FILE,
        na_values=["", " ", "?", "NA", "N/A", "null", "None"],
    )
    logger.info("Carregado: %s linhas x %s colunas", len(df), len(df.columns))

    existing_columns = [column for column in REQUIRED_COLUMNS if column in df.columns]
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        logger.warning("Colunas nao encontradas: %s", ", ".join(missing_columns))

    if TARGET_COLUMN not in existing_columns:
        raise ValueError(f"Coluna alvo obrigatoria ausente: {TARGET_COLUMN}")

    data = clean_feature_types(df[existing_columns])
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    feature_columns = [column for column in existing_columns if column != TARGET_COLUMN]
    log_missing_values(data, feature_columns)

    labeled_mask = data[TARGET_COLUMN].isin([0, 1])
    labeled_data = data.loc[labeled_mask].copy()
    unlabeled_data = data.loc[~labeled_mask].copy()
    unlabeled_data[TARGET_COLUMN] = -1

    if labeled_data.empty:
        raise ValueError("Nao ha amostras com CKD progression igual a 0 ou 1.")

    train_validation_df, test_df = train_test_split(
        labeled_data,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labeled_data[TARGET_COLUMN],
    )
    labeled_train, validation_df = train_test_split(
        train_validation_df,
        test_size=0.125,
        random_state=RANDOM_STATE,
        stratify=train_validation_df[TARGET_COLUMN],
    )

    train_df = pd.concat([labeled_train, unlabeled_data], ignore_index=True)

    train_df, validation_df, test_df = impute_features(
        train_df, validation_df, test_df, feature_columns
    )
    train_df[TARGET_COLUMN] = train_df[TARGET_COLUMN].astype("int64")
    validation_df[TARGET_COLUMN] = validation_df[TARGET_COLUMN].astype("int64")
    test_df[TARGET_COLUMN] = test_df[TARGET_COLUMN].astype("int64")

    if train_df[feature_columns].isna().any().any():
        raise RuntimeError("Restaram valores faltantes nos atributos de treino.")
    if validation_df[feature_columns].isna().any().any():
        raise RuntimeError("Restaram valores faltantes nos atributos de validacao.")
    if test_df[feature_columns].isna().any().any():
        raise RuntimeError("Restaram valores faltantes nos atributos de teste.")

    known_train_labels = int(train_df[TARGET_COLUMN].isin([0, 1]).sum())
    unlabeled_train_rows = int((train_df[TARGET_COLUMN] == -1).sum())
    logger.info("Treino: %s linhas (%s rotuladas, %s nao rotuladas)",
                len(train_df), known_train_labels, unlabeled_train_rows)
    logger.info("Validacao: %s linhas, todas com rotulo conhecido", len(validation_df))
    logger.info("Teste: %s linhas, todas com rotulo conhecido", len(test_df))

    train_df.to_csv(TRAIN_OUTPUT, index=False)
    validation_df.to_csv(VALIDATION_OUTPUT, index=False)
    test_df.to_csv(TEST_OUTPUT, index=False)
    logger.info("Train salvo: %s", TRAIN_OUTPUT)
    logger.info("Validacao salva: %s", VALIDATION_OUTPUT)
    logger.info("Test salvo: %s", TEST_OUTPUT)

    return train_df, validation_df, test_df

def create_semi_labeled_datasets(df_train, label_column=TARGET_COLUMN):
    logger.info("=" * 70)
    logger.info("CRIANDO VERSOES SEMI-ROTULADAS")
    logger.info("=" * 70)

    known_label_mask = df_train[label_column].isin([0, 1])
    known_label_count = int(known_label_mask.sum())
    original_unlabeled_count = int((~known_label_mask).sum())
    if known_label_count == 0:
        raise ValueError("O conjunto de treino nao possui rotulos 0/1.")

    output_100 = os.path.join(OUTPUT_DIR, "ckd_train_100.csv")
    df_train.to_csv(output_100, index=False)
    logger.info("Versao 100%%: %s", output_100)
    logger.info("  %s rotulos conhecidos; %s amostras originalmente nao rotuladas",
                known_label_count, original_unlabeled_count)

    rng = np.random.default_rng(RANDOM_STATE)
    class_orders = {}
    for label_class in sorted(df_train.loc[known_label_mask, label_column].unique()):
        class_indices = df_train.index[df_train[label_column] == label_class].to_numpy()
        class_orders[label_class] = rng.permutation(class_indices)

    for labeled_pct in range(90, 0, -10):
        selected_indices = []
        for ordered_indices in class_orders.values():
            keep_count = max(1, int(round(len(ordered_indices) * labeled_pct / 100)))
            selected_indices.extend(ordered_indices[:keep_count])

        semi_df = df_train.copy()
        hidden_label_mask = known_label_mask & ~semi_df.index.isin(selected_indices)
        semi_df.loc[hidden_label_mask, label_column] = -1
        semi_df[label_column] = semi_df[label_column].astype("int64")

        output_file = os.path.join(OUTPUT_DIR, f"ckd_train_{labeled_pct}.csv")
        semi_df.to_csv(output_file, index=False)

        known_count = int(semi_df[label_column].isin([0, 1]).sum())
        unlabeled_count = int((semi_df[label_column] == -1).sum())
        logger.info("Versao %s%%: %s rotulos conhecidos (%.1f%% dos rotulos originais), %s sem rotulo",
                    labeled_pct,
                    known_count,
                    known_count / known_label_count * 100,
                    unlabeled_count)

    logger.info("Versoes semi-rotuladas criadas com sucesso.")


if __name__ == "__main__":
    train_data, _, _ = main()
    create_semi_labeled_datasets(train_data)
