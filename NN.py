import numpy as np

class Node:
    def __init__(self, n_in, lr=0.5):
        self.lr = lr
        self.w = np.random.rand(n_in + 1) - 0.5

    def forward(self, x):
        self.x = np.append(1, x)
        self.a = self.activation(self.x @ self.w)
        return self.a

    def backward(self, grad):
        delta = grad * self.derivative(self.a)
        back = delta * self.w[1:]
        self.w -= self.lr * delta * self.x
        return back


class Sigmoid(Node):
    def activation(self, v): return 1 / (1 + np.exp(-v))
    def derivative(self, a): return a * (1 - a)

class Tanh(Node):
    def activation(self, v): return np.tanh(v)
    def derivative(self, a): return 1 - a ** 2


class Layer:
    def __init__(self, n_in, n_out, node=Sigmoid, lr=0.5):
        self.nodes = [node(n_in, lr) for _ in range(n_out)]

    def forward(self, x):
        return np.array([n.forward(x) for n in self.nodes])

    def backward(self, grad):
        return sum(n.backward(g) for n, g in zip(self.nodes, grad))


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

    def fit(self, X, y, epochs=10000, mse_threshold=0, print_every=1):
        y = np.array(y)
        # turn one-hot targets into class numbers, so we can compare with predict()
        labels = y.flatten() if y.ndim == 1 or y.shape[1] == 1 else np.argmax(y, axis=1)

        self.mse_history = []
        for epoch in range(1, epochs + 1):
            for xi, yi in zip(X, y):
                grad = self.forward(xi) - yi
                for layer in reversed(self.layers):
                    grad = layer.backward(grad)

            mse = np.mean([(yi - self.forward(xi)) ** 2 for xi, yi in zip(X, y)])
            self.mse_history.append(mse)
            acc = np.mean(np.array(self.predict(X)) == labels)

            if epoch % print_every == 0 or epoch == 1:
                print(f"Epoch {epoch}/{epochs} - Err: {mse:.6f} - Acc: {acc * 100:.2f}%")

            if mse <= mse_threshold:
                break