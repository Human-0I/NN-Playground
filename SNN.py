import numpy as np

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

