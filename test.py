import numpy as np
import pandas as pd


class Neuron:
    def __init__(self, num_features=2, lr=0.01, bias=True, seed=None):
        self.lr = lr
        self.bias = bias
        self.weights = np.random.default_rng(seed).random(num_features + bias)
        self.mse_history = []

    def _prepare(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.bias:
            X = np.hstack([np.ones((X.shape[0], 1)), X])
        return X

    def activation(self, v):
        raise NotImplementedError

    def predict(self, X):
        return self.activation(self._prepare(X) @ self.weights)

    def fit(self, X, y, epochs=10, mse_threshold=0):
        X = self._prepare(X)
        self.mse_history = []
        for _ in range(epochs):
            for xi, yi in zip(X, y):
                self.weights += self.lr * (yi - self.activation(xi @ self.weights)) * xi
            mse = np.mean((y - self.activation(X @ self.weights)) ** 2)
            self.mse_history.append(mse)
            if mse <= mse_threshold:
                break


class Perceptron(Neuron):
    def activation(self, v):
        return np.where(v >= 0, 1, 0)


class Adaline(Neuron):
    def activation(self, v):
        return v

    def predict(self, X):
        return np.where(super().predict(X) >= 0.5, 1, 0)


df = pd.read_csv("penguins.csv")
df["OriginLocation"] = pd.factorize(df["OriginLocation"])[0]
num = df.columns.drop("Species")
df[num] = df[num].fillna(df.groupby("Species")[num].transform("median"))
print(df[num])

def run(df, features, c1, c2, model_cls, lr=0.01, epochs=100,
        mse_threshold=0, bias=True, seed=None):
    d = df[df["Species"].isin([c1, c2])]
    train = d.groupby("Species").sample(30, random_state=seed)
    test = d.drop(train.index)

    mean, std = train[features].mean(), train[features].std()
    X_train = ((train[features] - mean) / std).to_numpy()
    X_test = ((test[features] - mean) / std).to_numpy()
    y_train = (train["Species"] == c2).astype(int).to_numpy()
    y_test = (test["Species"] == c2).astype(int).to_numpy()

    model = model_cls(len(features), lr, bias, seed)
    model.fit(X_train, y_train, epochs, mse_threshold)
    pred = model.predict(X_test)

    cm = np.zeros((2, 2), dtype=int)          # rows = true, cols = predicted
    for t, p in zip(y_test, pred):
        cm[t][p] += 1
    return cm, np.trace(cm) / cm.sum(), model


COMBOS = [  # (class 1, class 2, features)
    ("Adelie", "Gentoo", ["CulmenLength", "FlipperLength"]),
    ("Adelie", "Gentoo", ["FlipperLength", "BodyMass"]),
    ("Adelie", "Gentoo", ["OriginLocation", "BodyMass"]),
    ("Chinstrap", "Gentoo", ["CulmenLength", "BodyMass"]),
    ("Chinstrap", "Gentoo", ["FlipperLength", "OriginLocation"]),
    ("Adelie", "Chinstrap", ["CulmenLength", "CulmenDepth"]),
    ("Adelie", "Chinstrap", ["CulmenLength", "OriginLocation"]),
    ("Adelie", "Chinstrap", ["CulmenDepth", "FlipperLength"]),
    ("Adelie", "Chinstrap", ["CulmenDepth", "BodyMass"]),
    ("Adelie", "Chinstrap", ["FlipperLength", "BodyMass"]),
]

if __name__ == "__main__":
    SEED = 0
    print(f"{'classes':<22}{'features':<36}{'Perceptron':>11}{'Adaline':>9}")
    for c1, c2, feats in COMBOS:
        _, p_acc, _ = run(df, feats, c1, c2, Perceptron, seed=SEED)
        _, a_acc, _ = run(df, feats, c1, c2, Adaline, mse_threshold=0.05, seed=SEED)
        print(f"{c1 + ' vs ' + c2:<22}{', '.join(feats):<36}{p_acc:>11.3f}{a_acc:>9.3f}")