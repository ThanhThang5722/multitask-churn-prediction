from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow.keras import Input, Model, layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


SEED = 42
NUMERIC_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
TARGET_COLUMN = "Exited"
OUTPUT_DIR = Path("outputs")
MODEL_PATH = OUTPUT_DIR / "best_multitask_churn_model.keras"


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def credit_class(score: float) -> int:
    if score < 580:
        return 0
    if score <= 700:
        return 1
    return 2


def risk_level(score: float) -> str:
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def explain_customer(row: pd.Series, pred_credit: int) -> List[str]:
    reasons: List[str] = []

    if pred_credit == 0:
        reasons.append("Low credit score")
    elif pred_credit == 2:
        reasons.append("High credit score")

    if row["Balance"] < 1000:
        reasons.append("Very low balance")
    if row["Balance"] > 100000:
        reasons.append("High balance")
    if row["Tenure"] <= 2:
        reasons.append("New customer")
    if row["Age"] >= 60:
        reasons.append("Senior")

    if not reasons:
        reasons.append("No strong rule matched")

    return reasons


def simple_smote(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = SEED,
    k_neighbors: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    unique, counts = np.unique(y, return_counts=True)
    majority_label = unique[np.argmax(counts)]
    minority_label = unique[np.argmin(counts)]

    X_majority = X[y == majority_label]
    X_minority = X[y == minority_label]

    n_to_generate = len(X_majority) - len(X_minority)
    if n_to_generate <= 0 or len(X_minority) < 2:
        return X.copy(), y.copy()

    neighbor_count = min(k_neighbors, len(X_minority) - 1)
    neighbors = NearestNeighbors(n_neighbors=neighbor_count + 1)
    neighbors.fit(X_minority)
    neighbor_indices = neighbors.kneighbors(X_minority, return_distance=False)[:, 1:]

    synthetic_samples = []
    for _ in range(n_to_generate):
        idx = rng.integers(0, len(X_minority))
        base = X_minority[idx]
        nn_idx = rng.choice(neighbor_indices[idx])
        neighbor = X_minority[nn_idx]
        gap = rng.random()
        synthetic = base + gap * (neighbor - base)
        synthetic_samples.append(synthetic)

    X_synthetic = np.asarray(synthetic_samples, dtype=np.float32)
    y_synthetic = np.full(len(X_synthetic), minority_label, dtype=y.dtype)

    X_resampled = np.vstack([X, X_synthetic])
    y_resampled = np.concatenate([y, y_synthetic])
    return X_resampled, y_resampled


@dataclass
class Preprocessor:
    numeric_features: List[str]
    categorical_features: List[str]
    group_medians_: Dict[Tuple[str, str], pd.Series] | None = None
    global_numeric_median_: pd.Series | None = None
    categorical_imputer_: SimpleImputer | None = None
    clip_bounds_: Dict[str, Tuple[float, float]] | None = None
    encoder_: OneHotEncoder | None = None
    scaler_: StandardScaler | None = None
    feature_names_: List[str] | None = None

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        train_df = df.copy()
        self.global_numeric_median_ = train_df[self.numeric_features].median()
        self.group_medians_ = {
            key: group[self.numeric_features].median()
            for key, group in train_df.groupby(["Geography", "Gender"], dropna=False)
        }

        self.categorical_imputer_ = SimpleImputer(strategy="most_frequent")
        train_df[self.categorical_features] = self.categorical_imputer_.fit_transform(
            train_df[self.categorical_features]
        )

        train_df[self.numeric_features] = self._impute_numeric(train_df)

        self.clip_bounds_ = {
            col: (
                float(train_df[col].quantile(0.01)),
                float(train_df[col].quantile(0.99)),
            )
            for col in self.numeric_features
        }
        for col, (lower, upper) in self.clip_bounds_.items():
            train_df[col] = train_df[col].clip(lower=lower, upper=upper)

        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded = self.encoder_.fit_transform(train_df[self.categorical_features])
        encoded_names = list(
            self.encoder_.get_feature_names_out(self.categorical_features)
        )

        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(train_df[self.numeric_features])
        self.feature_names_ = self.numeric_features + encoded_names
        _ = np.concatenate([scaled, encoded], axis=1)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if (
            self.group_medians_ is None
            or self.global_numeric_median_ is None
            or self.categorical_imputer_ is None
            or self.clip_bounds_ is None
            or self.encoder_ is None
            or self.scaler_ is None
        ):
            raise ValueError("Preprocessor must be fitted before transform().")

        data = df.copy()
        data[self.categorical_features] = self.categorical_imputer_.transform(
            data[self.categorical_features]
        )
        data[self.numeric_features] = self._impute_numeric(data)

        for col, (lower, upper) in self.clip_bounds_.items():
            data[col] = data[col].clip(lower=lower, upper=upper)

        scaled = self.scaler_.transform(data[self.numeric_features])
        encoded = self.encoder_.transform(data[self.categorical_features])
        return np.concatenate([scaled, encoded], axis=1).astype(np.float32)

    def _impute_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.group_medians_ is None or self.global_numeric_median_ is None:
            raise ValueError("Numeric imputers are not initialized.")

        numeric = df[self.numeric_features].copy()
        for idx, row in df.iterrows():
            group_key = (row.get("Geography"), row.get("Gender"))
            group_median = self.group_medians_.get(group_key, self.global_numeric_median_)
            numeric.loc[idx] = numeric.loc[idx].fillna(group_median).fillna(
                self.global_numeric_median_
            )
        return numeric


def build_model(input_dim: int, learning_rate: float = 0.001) -> Model:
    inputs = Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)

    churn_output = layers.Dense(1, activation="sigmoid", name="churn")(x)
    credit_output = layers.Dense(3, activation="softmax", name="credit")(x)
    balance_output = layers.Dense(1, activation="sigmoid", name="balance")(x)

    model = Model(inputs=inputs, outputs=[churn_output, credit_output, balance_output])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss={
            "churn": "binary_crossentropy",
            "credit": "categorical_crossentropy",
            "balance": "binary_crossentropy",
        },
        loss_weights={"churn": 1.0, "credit": 0.5, "balance": 0.5},
        metrics={
            "churn": ["accuracy"],
            "credit": ["accuracy"],
            "balance": ["accuracy"],
        },
    )
    return model


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def compute_multiclass_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def align_auxiliary_labels(
    X_original: np.ndarray,
    y_aux: np.ndarray,
    X_resampled: np.ndarray,
    n_neighbors: int = 5,
) -> np.ndarray:
    knn = KNeighborsClassifier(n_neighbors=min(n_neighbors, len(X_original)))
    knn.fit(X_original, y_aux)
    return knn.predict(X_resampled)


def maybe_run_xai(
    enabled: bool,
    model: Model,
    X_background: np.ndarray,
    X_samples: np.ndarray,
    feature_names: List[str],
) -> Dict[str, object]:
    if not enabled:
        return {}

    xai_results: Dict[str, object] = {}

    try:
        import shap

        background = X_background[:50]

        def churn_predict(data: np.ndarray) -> np.ndarray:
            return model.predict(data, verbose=0)[0].reshape(-1)

        explainer = shap.KernelExplainer(churn_predict, background)
        shap_values = explainer.shap_values(X_samples[:10], nsamples=100)
        mean_abs = np.abs(np.asarray(shap_values)).mean(axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:5]
        xai_results["shap_top_features"] = [
            feature_names[i] for i in top_idx.tolist()
        ]
    except Exception as exc:
        xai_results["shap_error"] = str(exc)

    try:
        from lime.lime_tabular import LimeTabularExplainer

        explainer = LimeTabularExplainer(
            training_data=X_background,
            feature_names=feature_names,
            class_names=["stay", "churn"],
            mode="classification",
        )

        def churn_predict_proba(data: np.ndarray) -> np.ndarray:
            churn_prob = model.predict(data, verbose=0)[0].reshape(-1, 1)
            return np.hstack([1 - churn_prob, churn_prob])

        lime_exp = explainer.explain_instance(
            X_samples[0], churn_predict_proba, num_features=5
        )
        xai_results["lime_top_features"] = [feat for feat, _ in lime_exp.as_list()]
    except Exception as exc:
        xai_results["lime_error"] = str(exc)

    if "shap_top_features" in xai_results and "lime_top_features" in xai_results:
        shap_set = set(xai_results["shap_top_features"])
        lime_set = set(xai_results["lime_top_features"])
        union = shap_set | lime_set
        xai_results["jaccard_similarity"] = (
            len(shap_set & lime_set) / len(union) if union else 0.0
        )

    return xai_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reimplement the multi-task churn prediction paper."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/churn.csv"),
        help="Path to the churn dataset.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--enable-xai",
        action="store_true",
        help="Run optional SHAP/LIME comparison if available.",
    )
    args = parser.parse_args()

    set_seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(args.data_path)

    df["credit_label"] = df["CreditScore"].apply(credit_class)
    df["balance_label"] = (df["Balance"] > 100000).astype(int)

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    modeling_df = df[feature_columns + [TARGET_COLUMN, "credit_label", "balance_label"]]

    train_idx, test_idx = train_test_split(
        modeling_df.index,
        test_size=0.2,
        stratify=modeling_df[TARGET_COLUMN],
        random_state=SEED,
    )

    train_df = modeling_df.loc[train_idx].reset_index(drop=True)
    test_df = modeling_df.loc[test_idx].reset_index(drop=True)

    preprocessor = Preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(train_df)

    X_train = preprocessor.transform(train_df[feature_columns])
    X_test = preprocessor.transform(test_df[feature_columns])

    y_c_train = train_df[TARGET_COLUMN].to_numpy()
    y_c_test = test_df[TARGET_COLUMN].to_numpy()

    y_s_train = train_df["credit_label"].to_numpy()
    y_s_test = test_df["credit_label"].to_numpy()

    y_b_train = train_df["balance_label"].to_numpy()
    y_b_test = test_df["balance_label"].to_numpy()

    X_resampled, y_c_resampled = simple_smote(X_train, y_c_train, random_state=SEED)
    y_s_resampled = align_auxiliary_labels(X_train, y_s_train, X_resampled)
    y_b_resampled = align_auxiliary_labels(X_train, y_b_train, X_resampled)

    y_s_resampled_cat = tf.keras.utils.to_categorical(y_s_resampled, num_classes=3)
    y_s_test_cat = tf.keras.utils.to_categorical(y_s_test, num_classes=3)

    model = build_model(X_resampled.shape[1], learning_rate=args.learning_rate)

    callbacks = [
        EarlyStopping(
            monitor="val_churn_accuracy",
            patience=8,
            restore_best_weights=True,
            mode="max",
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_churn_accuracy",
            save_best_only=True,
            mode="max",
        ),
    ]

    history = model.fit(
        X_resampled,
        {
            "churn": y_c_resampled,
            "credit": y_s_resampled_cat,
            "balance": y_b_resampled,
        },
        validation_split=0.2,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1,
        callbacks=callbacks,
    )

    churn_prob_test, credit_prob_test, balance_prob_test = model.predict(
        X_test, verbose=0
    )
    churn_pred_test = (churn_prob_test.ravel() >= 0.5).astype(int)
    credit_pred_test = np.argmax(credit_prob_test, axis=1)
    balance_pred_test = (balance_prob_test.ravel() >= 0.5).astype(int)

    metrics = {
        "churn": compute_metrics(y_c_test, churn_pred_test),
        "credit": compute_multiclass_metrics(y_s_test, credit_pred_test),
        "balance": compute_metrics(y_b_test, balance_pred_test),
    }

    X_all = preprocessor.transform(df[feature_columns])
    churn_prob_all, credit_prob_all, _ = model.predict(X_all, verbose=0)
    churn_prob_all = churn_prob_all.ravel()
    credit_pred_all = np.argmax(credit_prob_all, axis=1)

    results = df.copy()
    results["churn_probability"] = churn_prob_all
    results["risk_score"] = np.round(churn_prob_all * 100, 2)
    results["risk_level"] = results["risk_score"].apply(risk_level)
    results["predicted_credit_class"] = credit_pred_all
    results["explanation"] = [
        explain_customer(row, pred_credit)
        for (_, row), pred_credit in zip(results.iterrows(), credit_pred_all)
    ]

    high_risk = results[results["risk_score"] >= 70].sort_values(
        "risk_score", ascending=False
    )

    history_frame = pd.DataFrame(history.history)
    history_frame.to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    results.to_csv(OUTPUT_DIR / "customer_risk_predictions.csv", index=False)
    high_risk.to_csv(OUTPUT_DIR / "high_risk_customers.csv", index=False)

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    example_payload = results[
        ["CustomerId", "risk_score", "risk_level", "explanation"]
    ].head(20)
    example_records = [
        {
            "customer_id": str(row.CustomerId),
            "risk_score": float(row.risk_score),
            "risk_level": row.risk_level,
            "explanation": row.explanation,
        }
        for row in example_payload.itertuples()
    ]
    with open(OUTPUT_DIR / "prediction_examples.json", "w", encoding="utf-8") as f:
        json.dump(example_records, f, indent=2)

    xai_results = maybe_run_xai(
        enabled=args.enable_xai,
        model=model,
        X_background=X_resampled,
        X_samples=X_test,
        feature_names=preprocessor.feature_names_ or [],
    )
    if xai_results:
        with open(OUTPUT_DIR / "xai_results.json", "w", encoding="utf-8") as f:
            json.dump(xai_results, f, indent=2)

    print("Saved outputs to:", OUTPUT_DIR.resolve())
    print(json.dumps(metrics, indent=2))
    print(f"High-risk customers: {len(high_risk)}")


if __name__ == "__main__":
    main()
