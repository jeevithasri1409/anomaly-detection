import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORICAL = ["proto", "service", "state"]
DROP = ["id", "attack_cat", "label"]


def load(name):
    return pd.read_csv(f"data/UNSW_NB15_{name}-set.csv")


def features(df):
    return df.drop(columns=DROP, errors="ignore")


def build_preprocessor(X):
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    scale = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist",
                           min_frequency=100, sparse_output=False)
    return ColumnTransformer([("num", scale, numeric), ("cat", onehot, CATEGORICAL)])


def score(model, X):
    """Reconstruction error per row."""
    return np.mean((X - model.predict(X, batch_size=1024, verbose=0)) ** 2, axis=1)


def report(y, pred, scores):
    tn, fp, _, _ = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred),
            "false_alarm_rate": fp / (fp + tn),
            "roc_auc": roc_auc_score(y, scores)}
