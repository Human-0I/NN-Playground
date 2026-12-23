import numpy as np


class Node:
    def __init__(self, n_in, lr=0.5, bias=1, seed=None):
        self.lr = lr
        self.bias = bias
        self.w = np.random.default_rng(seed).uniform(-0.5, 0.5, n_in + bias)

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        self.x = np.concatenate(([1.0], x)) if self.bias else x
        self.a = self.activation(self.x @ self.w)
        return self.a

    def backward(self, grad):
        delta = grad * self.derivative(self.a)
        back = delta * self.w[1:] if self.bias else delta * self.w
        self.w -= self.lr * delta * self.x
        return back


class Sigmoid(Node):
    def activation(self, v):
        return 1 / (1 + np.exp(-v))

    def derivative(self, a):
        return a * (1 - a)


class Tanh(Node):
    def activation(self, v):
        return np.tanh(v)

    def derivative(self, a):
        return 1 - a**2


class Layer:
    def __init__(self, n_in, n_out, node=Sigmoid, lr=0.5, bias=True, seed=None):
        rng = np.random.default_rng(seed)
        self.nodes = [
            node(n_in, lr, bias, seed=int(rng.integers(0, 2**31))) for _ in range(n_out)
        ]

    def forward(self, x):
        return np.array([n.forward(x) for n in self.nodes])

    def backward(self, grad):
        return np.sum([n.backward(g) for n, g in zip(self.nodes, grad)], axis=0)


class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def predict(self, X):
        outs = [self.forward(x) for x in X]
        if len(outs[0]) == 1:
            return [int(o[0] >= 0.5) for o in outs]
        return [int(np.argmax(o)) for o in outs]

    def fit(self, X, y, epochs=1000, mse_threshold=0, print_every=0, seed=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(seed)
        self.mse_history = []

        for epoch in range(1, epochs + 1):
            for i in rng.permutation(len(X)):
                grad = self.forward(X[i]) - y[i]
                for layer in reversed(self.layers):
                    grad = layer.backward(grad)

            mse = np.mean([(yi - self.forward(xi)) ** 2 for xi, yi in zip(X, y)])
            self.mse_history.append(mse)

            if print_every and epoch % print_every == 0:
                acc = np.mean(np.array(self.predict(X)) == y.argmax(axis=1))
                print(
                    f"Epoch {epoch}/{epochs} - Err: {mse:.6f} - Acc: {acc * 100:.2f}%"
                )

            if mse <= mse_threshold:
                break
