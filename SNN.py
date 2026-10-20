import numpy as np
import pandas as pd


class Neuron:
    threshold = 0

    def __init__(self, num_features, lr=0.01, bias=True, seed=None):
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

    def line(self, x1):
        b = self.weights[0] if self.bias else 0
        return (self.threshold - b - self.weights[-2] * x1) / self.weights[-1]

    def fit(self, X, y, epochs=100, mse_threshold=0):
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
    threshold = 0.5

    def activation(self, v):
        return v

    def predict(self, X):
        return np.where(super().predict(X) >= self.threshold, 1, 0)


df = pd.read_csv("data/penguins.csv")
df["OriginLocation"] = pd.factorize(df["OriginLocation"])[0]
num = df.columns.drop("Species")
df[num] = df[num].fillna(df.groupby("Species")[num].transform("median"))


def confusion_matrix(y_true, y_pred, labels):
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return pd.DataFrame(
        cm, index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels]
    )


def run(
    df,
    features,
    c1,
    c2,
    model_cls,
    lr=0.01,
    epochs=100,
    mse_threshold=0,
    bias=True,
    seed=None,
):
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
    model.X_train, model.y_train = X_train, y_train
    cm = confusion_matrix(y_test, model.predict(X_test), (c1, c2))
    return cm, np.trace(cm.values) / cm.values.sum(), model


COMBOS = [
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
        print(
            f"{c1 + ' vs ' + c2:<22}{', '.join(feats):<36}{p_acc:>11.3f}{a_acc:>9.3f}"
        )

    import matplotlib.pyplot as plt

    cm, acc, model = run(
        df, ["CulmenLength", "FlipperLength"], "Adelie", "Gentoo", Adaline, seed=0
    )
    X, y = model.X_train, model.y_train
    plt.scatter(X[y == 0, 0], X[y == 0, 1], label="Adelie")
    plt.scatter(X[y == 1, 0], X[y == 1, 1], label="Gentoo")
    x1 = np.array([X[:, 0].min(), X[:, 0].max()])
    plt.plot(x1, model.line(x1), "k-")
    plt.ylim(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)
    plt.xlabel("CulmenLength")
    plt.ylabel("FlipperLength")
    plt.legend()
    plt.show()
