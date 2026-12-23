from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from SNN import Perceptron, Adaline

FEATURES = [
    "CulmenLength",
    "CulmenDepth",
    "FlipperLength",
    "OriginLocation",
    "BodyMass",
]
SPECIES = ["Adelie", "Chinstrap", "Gentoo"]


def load_data():
    df = pd.read_csv(Path("data") / "penguins.csv")
    df["Species"] = pd.factorize(df["Species"])[0]
    codes = pd.factorize(df["OriginLocation"])[0]
    df["OriginLocation"] = pd.Series(codes, index=df.index).where(codes != -1)
    return df


def split(df, n_train=30, seed=42):
    train_parts, test_parts = [], []
    for s in sorted(df["Species"].unique()):
        sub = df[df["Species"] == s].sample(frac=1, random_state=seed)
        train_parts.append(sub.iloc[:n_train])
        test_parts.append(sub.iloc[n_train:])
    return pd.concat(train_parts).copy(), pd.concat(test_parts).copy()


@dataclass
class TrainingResult:
    model: object
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_accuracy: float
    test_accuracy: float
    final_mse: float
    confusion_matrix: pd.DataFrame


def train_model(
    df,
    features,
    class_a,
    class_b,
    model_name,
    lr=0.01,
    epochs=50,
    use_bias=True,
    seed=42,
    mse_threshold=0.0,
):

    train, test = split(df)

    medians = train[FEATURES].median()
    train[FEATURES] = train[FEATURES].fillna(medians)
    test[FEATURES] = test[FEATURES].fillna(medians)

    means = train[FEATURES].mean()
    stds = train[FEATURES].std()
    train[FEATURES] = (train[FEATURES] - means) / stds
    test[FEATURES] = (test[FEATURES] - means) / stds

    ia, ib = SPECIES.index(class_a), SPECIES.index(class_b)
    train = train[train["Species"].isin([ia, ib])]
    test = test[test["Species"].isin([ia, ib])]

    x_train = train[features].to_numpy()
    y_train = (train["Species"] == ib).astype(int).to_numpy()
    x_test = test[features].to_numpy()
    y_test = (test["Species"] == ib).astype(int).to_numpy()

    Model = Perceptron if model_name == "Perceptron" else Adaline
    model = Model(num_features=len(features), lr=lr, bias=use_bias, seed=int(seed))
    model.fit(x_train, y_train, epochs=epochs, mse_threshold=mse_threshold)

    train_acc = np.mean(model.predict(x_train) == y_train)
    test_acc = np.mean(model.predict(x_test) == y_test)
    final_mse = model.mse_history[-1]

    pred = model.predict(x_test)
    cm = pd.crosstab(
        pd.Series(y_test, name="Actual").map({0: class_a, 1: class_b}),
        pd.Series(pred, name="Predicted").map({0: class_a, 1: class_b}),
    )
    return TrainingResult(
        model,
        x_train,
        y_train,
        x_test,
        y_test,
        float(train_acc),
        float(test_acc),
        float(final_mse),
        cm,
    )
