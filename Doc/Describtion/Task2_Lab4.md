# Task 2 — Multi-Layer Perceptron with Backpropagation (Lab 4)

## 1. Task overview

Task 2 implements a **Multi-Layer Perceptron (MLP)** trained using **backpropagation**. It classifies penguins into three species:

- Adelie
- Chinstrap
- Gentoo

The network receives all five dataset features. The user chooses the hidden-layer structure, activation function, learning rate, number of epochs, bias setting, and random seed.

After training, the program reports training and test accuracy, displays the MSE curve and confusion matrix, and allows a user to enter one penguin's measurements for classification.

The task follows Lab 4's concepts: forward propagation, error calculation, backward propagation, gradients, and weight updates.

## 2. Dataset and task requirements

The dataset contains 150 samples: 50 samples from each of the three species. The five input features are:

1. `CulmenLength`
2. `CulmenDepth`
3. `FlipperLength`
4. `OriginLocation`
5. `BodyMass`

The Lab 4 task requires a multi-layer neural network that classifies the three classes. Each class contributes 30 training samples and 20 test samples. The user provides the number of hidden layers, neurons in each layer, learning rate, number of epochs, bias option, and activation function (Sigmoid or Tanh). The trained network must be evaluated using a confusion matrix and overall accuracy. It must also classify a single user-entered sample using forward propagation.

## 3. Data preparation and split

### Loading and encoding

From `T2_train.py`:

```python
def load_data():
    df = pd.read_csv(Path("data") / "penguins.csv")
    df["Species"] = pd.factorize(df["Species"])[0]

    codes = pd.factorize(df["OriginLocation"])[0]
    df["OriginLocation"] = pd.Series(
        codes, index=df.index
    ).where(codes != -1)

    return df
```

Species labels and origin categories are converted to numeric values so they can be processed by NumPy.

### Shuffling and train/test split

```python
df = df.sample(
    frac=1, random_state=seed
).reset_index(drop=True)

train, test = split_ordered(df, n_train=30)
```

The split function takes 30 records of each species for training and the remaining 20 for testing. The resulting sets contain:

| Set      | Per species | Total |
| -------- | ----------: | ----: |
| Training |          30 |    90 |
| Testing  |          20 |    60 |
| Total    |          50 |   150 |

### Missing values and standardization

```python
medians = train[FEATURES].median()
train[FEATURES] = train[FEATURES].fillna(medians)
test[FEATURES] = test[FEATURES].fillna(medians)

means = train[FEATURES].mean()
stds = train[FEATURES].std()

train[FEATURES] = (train[FEATURES] - means) / stds
test[FEATURES] = (test[FEATURES] - means) / stds
```

The code calculates the median, mean, and standard deviation using training data only. It reuses those values to prepare the test data.

The standardization formula is:

$$
x_{\text{scaled}}=\frac{x-\mu_{\text{train}}}
{\sigma_{\text{train}}}
$$

## 4. Neural-network concepts

### 4.1 Multi-Layer Perceptron

A Multi-Layer Perceptron is a feed-forward neural network containing:

- **Input layer:** receives the input features.
- **Hidden layer(s):** learn patterns from the input.
- **Output layer:** produces one output value for each class.

This task has five input features and three output neurons. The user controls the number of hidden layers and the number of neurons in each one.

For example, entering `8, 8` creates two hidden layers with eight neurons each:

```text
Input layer       Hidden 1       Hidden 2       Output layer
  5 features  ->   8 neurons  ->   8 neurons  ->   3 neurons
```

### 4.2 Weighted sum and bias

Each neuron calculates a weighted sum of its incoming values and adds its bias:

$$
z_j=b_j+\sum_i w_{ij}a_i
$$

Then it applies an activation function:

$$
a_j=f(z_j)
$$

Here, 

$$
a_i
$$

 is an input or activation from the previous layer, 
$$
w_{ij}
$$

 is a connection weight, and 
$$
b_j
$$

 is the bias.

When bias is enabled, the implementation prepends a constant input of 1. The corresponding weight is trained in the same way as the other weights.

### 4.3 Activation functions

The program supports two activation functions.

**Sigmoid**

$$
f(z)=\frac{1}{1+e^{-z}}
$$

Its derivative can be calculated from its output:

$$
f'(z)=f(z)(1-f(z))
$$

Sigmoid produces values between 0 and 1.

**Tanh**

$$
f(z)=\tanh(z)
$$

Its derivative can be calculated from its output:

$$
f'(z)=1-f(z)^2
$$

Tanh produces values between -1 and 1.

The derivative is used during backpropagation to calculate how strongly each neuron's weighted input contributed to the error.

### 4.4 One-hot encoding

The network has three output neurons, one for each species. The correct class is represented by a one-hot vector:

| Species   | Target        |
| --------- | ------------- |
| Adelie    | `[1, 0, 0]` |
| Chinstrap | `[0, 1, 0]` |
| Gentoo    | `[0, 0, 1]` |

The code creates these vectors using NumPy:

```python
def to_one_hot(labels, num_classes=3):
    return np.eye(num_classes)[labels]

y_train = to_one_hot(
    train["Species"].to_numpy()
)
y_test = to_one_hot(
    test["Species"].to_numpy()
)
```

Only one position is 1; the other positions are 0.

### 4.5 Forward propagation

Forward propagation moves information from the input layer toward the output layer.

For each layer:

1. Receive the previous layer's outputs.
2. Calculate each neuron's weighted sum.
3. Apply its activation function.
4. Send the new activations to the next layer.

The final output contains three activations, one for each species.

### 4.6 Backpropagation

Backpropagation calculates the error signal for each neuron, starting at the output layer and moving backward through the hidden layers.

The code starts with the output difference:

$$
e=o-y
$$

where 

$o$ is the network output and

$y$ is the target vector.

For an output neuron:

$$
\delta_j=(o_j-y_j)f'(z_j)
$$

For a hidden neuron:

$$
\delta_i=f'(z_i)\sum_j w_{ij}\delta_j
$$

The hidden neuron receives error contributions from the neurons in the next layer to which it connects.

### 4.7 Weight update

The implementation uses this update:

$$
w \leftarrow w-\eta\delta a
$$

where 

$$
\eta
$$

 is the learning rate, 
$$
\delta
$$

 is the error signal, and $a$ is the activation entering the connection.

The Lab 4 slides show the equivalent rule using the opposite error-signal convention:

$$
w_{\text{new}}=w_{\text{old}}+\eta\delta a
$$

The signs differ because the code defines its error signal as output minus target, while the slide's update uses target minus output.

The bias weight is updated in the same way because its input is the constant 1.

### 4.8 Mean squared error

The implementation tracks the mean squared error between the target vectors and network outputs:

$$
MSE=\operatorname{mean}\left((y-o)^2\right)
$$

The MSE is calculated after every epoch and stored so the GUI can draw the error curve.

## 5. Code implementation

### 5.1 `NN.py` — the neural-network engine

This file contains the neuron, layer, and network classes.

**Node**

A `Node` represents one neuron. It stores the weights and implements forward and backward calculations.

```python
class Node:
    def __init__(self, n_in, lr=0.5,
                 bias=1, seed=None):
        self.lr = lr
        self.bias = bias
        self.w = np.random.default_rng(
            seed
        ).uniform(-0.5, 0.5, n_in + bias)

    def forward(self, x):
        x = np.asarray(x, dtype=float)

        self.x = (
            np.concatenate(([1.0], x))
            if self.bias else x
        )

        self.a = self.activation(self.x @ self.w)
        return self.a
```

The forward method stores the prepared input and activation. These values are needed later during the backward step.

The backward method calculates the error signal, sends the error contribution to the previous layer, and updates the weights:

```python
def backward(self, grad):
    delta = grad * self.derivative(self.a)

    back = (
        delta * self.w[1:]
        if self.bias else delta * self.w
    )

    self.w -= self.lr * delta * self.x
    return back
```

**Sigmoid and Tanh**

These classes define the activation functions and their derivatives:

```python
class Sigmoid(Node):
    def activation(self, v):
        return 1 / (1 + np.exp(-v))

    def derivative(self, a):
        return a * (1 - a)


class Tanh(Node):
    def activation(self, v):
        return np.tanh(v)

    def derivative(self, a):
        return 1 - a ** 2
```

**Layer**

A layer contains multiple neurons. It runs all neurons during forward propagation and combines their backward contributions:

```python
class Layer:
    def __init__(self, n_in, n_out, node=Sigmoid,
                 lr=0.5, bias=True, seed=None):
        rng = np.random.default_rng(seed)

        self.nodes = [
            node(
                n_in, lr, bias,
                seed=int(rng.integers(0, 2**31))
            )
            for _ in range(n_out)
        ]

    def forward(self, x):
        return np.array([
            n.forward(x) for n in self.nodes
        ])

    def backward(self, grad):
        return np.sum([
            n.backward(g)
            for n, g in zip(self.nodes, grad)
        ], axis=0)
```

**Network**

The `Network` class connects the layers and controls training:

```python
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
```

For this three-class task, `argmax` selects the output neuron with the largest activation.

The training method performs forward propagation, calculates output error, and calls each layer's backward method in reverse order:

```python
for epoch in range(1, epochs + 1):
    for i in rng.permutation(len(X)):
        grad = self.forward(X[i]) - y[i]

        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    mse = np.mean([
        (yi - self.forward(xi)) ** 2
        for xi, yi in zip(X, y)
    ])

    self.mse_history.append(mse)
```

The samples are processed in a randomized order each epoch. The weights are updated after each sample, so this is online (stochastic) training rather than one update using the whole dataset.

### 5.2 `T2_train.py` — constructing and training the MLP

The activation class is selected from the user's setting:

```python
ActClass = (
    Sigmoid
    if activation_name == "Sigmoid"
    else Tanh
)
```

The hidden layers are created from the list of requested neuron counts. A final output layer with three neurons is then added:

```python
layers = []
in_nodes = len(FEATURES)

for i, n_out in enumerate(hidden_nodes):
    layers.append(
        Layer(
            in_nodes,
            n_out,
            node=ActClass,
            lr=lr,
            bias=use_bias,
            seed=seed + i
        )
    )
    in_nodes = n_out

layers.append(
    Layer(
        in_nodes,
        3,
        node=ActClass,
        lr=lr,
        bias=use_bias,
        seed=seed + 100
    )
)

model = Network(layers)
```

For an input of five features and hidden-layer setting `[8, 8]`, this creates the structure:

```text
5 -> 8 -> 8 -> 3
```

The model is trained with the prepared feature matrix and one-hot labels:

```python
model.fit(
    x_train,
    y_train,
    epochs=epochs,
    seed=seed,
    print_every=print_every
)
```

After training, the code calculates predictions and accuracy:

```python
train_pred = model.predict(x_train)
test_pred = model.predict(x_test)

train_acc = np.mean(
    train_pred == np.argmax(y_train, axis=1)
)
test_acc = np.mean(
    test_pred == np.argmax(y_test, axis=1)
)
```

The test confusion matrix is built manually:

```python
cm = np.zeros((3, 3), dtype=int)

for actual, pred in zip(
    np.argmax(y_test, axis=1), test_pred
):
    cm[actual][pred] += 1
```

This satisfies the task's evaluation requirement without using a built-in confusion-matrix metric.

### 5.3 `T2_GUI.py` — GUI summary

The Streamlit interface allows the user to choose:

- Sigmoid or Tanh.
- The number of hidden layers and neurons per layer, entered as comma-separated values (for example, `8, 8`).
- Learning rate and number of epochs.
- Bias on/off and random seed.

After training, it displays train/test accuracy, MSE per epoch, and the test confusion matrix. It also provides five input fields for entering one penguin and a **Predict species** button.

For a new sample, the GUI standardizes the values using the training means and standard deviations, then calls the trained network's `forward()` method. No backward step or weight update is performed during prediction.

## 6. Complete training workflow

1. Load the Penguins dataset.
2. Encode species and origin categories.
3. Shuffle the data and split each species into 30 training and 20 test samples.
4. Fill missing values using training medians.
5. Standardize using training means and standard deviations.
6. Convert species labels to one-hot vectors.
7. Select Sigmoid or Tanh.
8. Build the hidden layers and three-neuron output layer.
9. Initialize the network weights.
10. For each epoch, process the training samples in random order:
    - Forward propagation.
    - Calculate output difference.
    - Backpropagate the error.
    - Update weights and biases.
11. Calculate MSE after each epoch.
12. Predict training and test classes.
13. Calculate accuracy and the confusion matrix.
14. Use forward propagation to classify a new user-entered sample.

## 7. Evaluation

### Accuracy

$$
Accuracy=\frac{\text{Number of correct predictions}}
{\text{Total number of predictions}}
$$

There are 60 test samples: 20 from each species.

### Confusion matrix

The confusion matrix has three rows and three columns. Rows represent actual species, and columns represent predicted species.

|                  |              Predicted Adelie |           Predicted Chinstrap |              Predicted Gentoo |
| ---------------- | ----------------------------: | ----------------------------: | ----------------------------: |
| Actual Adelie    |                Correct Adelie | Adelie predicted as Chinstrap |    Adelie predicted as Gentoo |
| Actual Chinstrap | Chinstrap predicted as Adelie |             Correct Chinstrap | Chinstrap predicted as Gentoo |
| Actual Gentoo    |    Gentoo predicted as Adelie | Gentoo predicted as Chinstrap |                Correct Gentoo |

The diagonal cells are correct predictions. The other cells show classification errors.

### Lab 4 report experiments

The Lab 4 instructions ask for screenshots and the **best accuracy obtained with each activation function**, together with the parameters used to obtain those results.

For each best result, record:

- Activation function.
- Number of hidden layers.
- Neurons in each hidden layer.
- Learning rate.
- Number of epochs.
- Bias setting.
- Random seed.
- Training accuracy.
- Test accuracy.
- Confusion matrix and MSE plot.

## 8. Running the task

Run from the project directory containing `T2_GUI.py` and the `data` folder:

```bash
pip install numpy pandas matplotlib streamlit
streamlit run T2_GUI.py
```

Choose the network settings and press **Train**. After training, enter the five feature values for a penguin and press **Predict species**.

## 9. Important implementation notes

- Task 2 classifies all three species in one network.
- The network has five input features and three output neurons.
- The output class is selected with `argmax`. The code does not apply a softmax function.
- The selected Sigmoid or Tanh activation is used in the hidden layers and output layer.
- The implementation updates weights after each sample.
- MSE is calculated over the training set after each epoch.
- The training call does not set an MSE stopping threshold, so it normally runs for the selected number of epochs.
- The GUI reuses the training-set preprocessing values when classifying a new penguin.

## 10. Summary

Task 2 demonstrates how an MLP learns patterns through multiple layers. Forward propagation calculates the network output, backpropagation sends error information from the output layer toward the input layer, and weight updates improve the model. The final network classifies three penguin species and is evaluated using test accuracy and a confusion matrix.
