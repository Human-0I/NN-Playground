from pathlib import Path

import numpy as np
import pandas as pd

from NN import Sigmoid, Tanh, Network, Layer

FEATURES = ["CulmenLength", "CulmenDepth", "FlipperLength", "OriginLocation", "BodyMass"]
SPECIES = ["Adelie", "Chinstrap", "Gentoo"]


def load_data():
    df = pd.read_csv(Path("data") / "penguins.csv")
    df["Species"] = pd.factorize(df["Species"])[0]
    codes = pd.factorize(df["OriginLocation"])[0]
    df["OriginLocation"] = pd.Series(codes, index=df.index).where(codes != -1)
    
    return df


def split_ordered(df, n_train=30):
    train_parts, test_parts = [], []
    for s in sorted(df["Species"].unique()):
        sub = df[df["Species"] == s].reset_index(drop=True)
        train_parts.append(sub.iloc[:n_train])
        test_parts.append(sub.iloc[n_train:])
    return pd.concat(train_parts).copy(), pd.concat(test_parts).copy()


def train_mlp(df, activation_name, hidden_nodes,
              lr, epochs, use_bias, seed=42, print_every=1):
    
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    train, test = split_ordered(df, n_train=30)

    medians = train[FEATURES].median()
    train[FEATURES] = train[FEATURES].fillna(medians)
    test[FEATURES] = test[FEATURES].fillna(medians)

    means = train[FEATURES].mean()
    stds = train[FEATURES].std()
    train[FEATURES] = (train[FEATURES] - means) / stds
    test[FEATURES] = (test[FEATURES] - means) / stds

    x_train = train[FEATURES].to_numpy()
    x_test = test[FEATURES].to_numpy()

    def to_one_hot(labels, num_classes=3):
        return np.eye(num_classes)[labels]

    y_train = to_one_hot(train["Species"].to_numpy())
    y_test = to_one_hot(test["Species"].to_numpy())

    ActClass = Sigmoid if activation_name == "Sigmoid" else Tanh
    layers = []
    in_nodes = len(FEATURES)
    for i, n_out in enumerate(hidden_nodes):
        layers.append(Layer(in_nodes, n_out, node=ActClass,
                            lr=lr, bias=use_bias, seed=seed + i))
        in_nodes = n_out
    layers.append(Layer(in_nodes, 3, node=ActClass,
                        lr=lr, bias=use_bias, seed=seed + 100))

    model = Network(layers)
    model.fit(x_train, y_train, epochs=epochs, seed=seed, print_every=print_every)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    train_acc = np.mean(train_pred == np.argmax(y_train, axis=1))
    test_acc = np.mean(test_pred == np.argmax(y_test, axis=1))

    cm = np.zeros((3, 3), dtype=int)
    for actual, pred in zip(np.argmax(y_test, axis=1), test_pred):
        cm[actual][pred] += 1

    train_acc = np.mean(train_pred == np.argmax(y_train, axis=1))
    test_acc = np.trace(cm) / cm.sum()

    return model, train_acc, test_acc, cm, means, stds, medians