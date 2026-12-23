# Task 1 — Single-Layer Perceptron and Adaline (Lab 3)

## 1. Task overview

Task 1 implements and compares two single-layer neural-network classifiers:

- **Perceptron**
- **Adaline (Adaptive Linear Neuron)**

The program classifies **two selected penguin species** using **two selected input features** from the supplied Penguins dataset. After training, it draws a linear decision boundary, tests the classifier on unseen records, and reports accuracy and a confusion matrix.

The task covers the Lab 3 concepts: a single-layer perceptron, decision boundaries, bias, Adaline, mean squared error (MSE), and gradient descent.

## 2. Dataset and requirements

The dataset contains 150 samples: 50 Adelie, 50 Chinstrap, and 50 Gentoo. Each sample has five available features:

| Feature            | Description in the project  |
| ------------------ | --------------------------- |
| `CulmenLength`   | Culmen length               |
| `CulmenDepth`    | Culmen depth                |
| `FlipperLength`  | Flipper length              |
| `OriginLocation` | Categorical origin/location |
| `BodyMass`       | Body mass                   |

The target column is `Species`.

The Lab 3 instructions require:

- Select two features.
- Select two classes.
- Train with 30 non-repeated samples from each selected class.
- Test with the remaining 20 samples from each selected class.
- Implement both Perceptron and Adaline.
- Plot the two classes and the learned decision line.
- Calculate a confusion matrix and overall accuracy.
- Do not drop dataset rows.
- Preprocess `OriginLocation` before using it as a feature.
- Do not use a built-in confusion-matrix metric function.
- Prepare at least five feature/class combinations for each algorithm, including good and poor examples, and explain the plots.

## 3. Data preparation

The code first converts species names and origin categories into numeric values. It then creates the train/test split, fills missing feature values, and standardizes the features.

### Loading and encoding

From `T1_train.py`:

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

`pd.factorize()` assigns an integer code to each category. 	Missing origin values remain missing and are handled later by median filling.

### Train/test split

```python
def split(df, n_train=30, seed=42):
    train_parts, test_parts = [], []

    for s in sorted(df["Species"].unique()):
        sub = df[df["Species"] == s].sample(
            frac=1, random_state=seed
        )
        train_parts.append(sub.iloc[:n_train])
        test_parts.append(sub.iloc[n_train:])

    return (
        pd.concat(train_parts).copy(),
        pd.concat(test_parts).copy()
    )
```

The split is performed separately for each species. The first 30 shuffled records of each species go to training, and the remaining 20 go to testing. When two species are selected, the model therefore uses 60 training samples and 40 test samples.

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

Important: the medians, means, and standard deviations are calculated from the training data only. The same values are then applied to the test data. This prevents test-set information from leaking into training.

Standardization transforms a feature value as follows:

$$
x_{\text{scaled}} = \frac{x-\mu_{\text{train}}}{\sigma_{\text{train}}}
$$

where 

$$
\mu_{\text{train}}
$$

 is the training mean and 

$$
\sigma_{\text{train}}
$$

 is the training standard deviation.

## 4. Neural-network concepts

### 4.1 Single neuron

A neuron receives inputs, multiplies them by weights, adds a bias, and applies an activation function.

$$
z = b + \sum_{i=1}^{n} w_i x_i
$$

- **Inputs:** the two selected penguin features.
- **Weights:** learned values that control the contribution of each feature.
- **Bias:** a learned constant that shifts the decision boundary.
- **Activation function:** converts the weighted sum into the neuron's output.

For this task, the input layer contains two feature values and the model has one output neuron.

### 4.2 Decision boundary

A decision boundary separates the feature space into predicted classes. With two input features and a linear neuron, the boundary is a straight line.

For a threshold 

$$
\theta
$$

:			

$$
b+w_1x_1+w_2x_2=\theta
$$

Solving for the second feature:

$$
x_2=\frac{\theta-b-w_1x_1}{w_2}
$$

The implementation uses threshold 0 for Perceptron and threshold 0.5 for Adaline predictions. A straight line may not perfectly separate classes when their feature values overlap.

### 4.3 Bias

Bias is an additional trainable value added to the weighted sum. It allows the decision boundary to shift instead of forcing it to pass through the origin.

In `SNN.py`, the bias is implemented by adding a constant input equal to 1:

```python
def _prepare(self, X):
    X = np.atleast_2d(np.asarray(X, dtype=float))

    if self.bias:
        X = np.hstack([
            np.ones((X.shape[0], 1)), X
        ])

    return X
```

The weight associated with this constant input is the bias weight. If the GUI's bias option is disabled, the constant input is not added.

### 4.4 Perceptron

The Perceptron uses a hard-threshold activation:

$$
\hat{y} =
\begin{cases}
1 & z \geq 0\\
0 & z < 0
\end{cases}
$$

The Perceptron updates its weights when its prediction differs from the target:

$$
w \leftarrow w+\eta(y-\hat{y})x
$$

where:

- $w$ is the weight vector,
- $\eta$ is the learning rate,
- $y$ is the correct class,
- $\hat{y}$ is the predicted class,
- $x$ is the input vector, including the bias input when enabled.

The Perceptron learns from the classification result (0 or 1). It does not minimize a differentiable cost function in this implementation.

### 4.5 Adaline

Adaline means **Adaptive Linear Neuron**. It uses a linear activation during learning:

$$
a(z)=z
$$

It learns from the continuous output rather than only the final class label. The prediction is converted to a class using threshold 0.5:

$$
\hat{y} =
\begin{cases}
1 & a(z)\geq 0.5\\
0 & a(z)<0.5
\end{cases}
$$

Adaline uses mean squared error:

$$
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-a_i)^2
$$

Its sample-by-sample weight update in the supplied code is:

$$
w \leftarrow w+\eta(y-a)x
$$

The continuous output tells the model not only whether it was wrong, but also how far its output was from the target.

### 4.6 Gradient descent and learning rate

Gradient descent updates parameters in the direction that reduces a differentiable cost function. The learning rate controls the update size:

- A very large learning rate can overshoot the minimum and make training unstable.
- A very small learning rate can make training slow.
- A suitable learning rate gives useful progress without unstable updates.

The GUI lets the user change the learning rate and number of epochs.

## 5. Code implementation

### 5.1 `SNN.py` — neuron, Perceptron, and Adaline

The `Neuron` class stores the weights, learning rate, bias setting, and MSE history. It also provides shared input preparation and training logic.

```python
class Neuron:
    threshold = 0

    def __init__(self, num_features, lr=0.01,
                 bias=True, seed=None):
        self.lr = lr
        self.bias = bias
        self.weights = np.random.default_rng(
            seed
        ).random(num_features + bias)
        self.mse_history = []

    def predict(self, X):
        return self.activation(
            self._prepare(X) @ self.weights
        )
```

The base class leaves the activation function for its child classes to define. The Perceptron and Adaline implement different activation behavior:

```python
class Perceptron(Neuron):
    def activation(self, v):
        return np.where(v >= 0, 1, 0)


class Adaline(Neuron):
    threshold = 0.5

    def activation(self, v):
        return v

    def predict(self, X):
        return np.where(
            super().predict(X) >= self.threshold,
            1, 0
        )
```

The training loop performs one weight update for every training sample and calculates MSE after each epoch:

```python
def fit(self, X, y, epochs=100, mse_threshold=0):
    X = self._prepare(X)
    self.mse_history = []

    for _ in range(epochs):
        for xi, yi in zip(X, y):
            output = self.activation(xi @ self.weights)
            self.weights += (
                self.lr * (yi - output) * xi
            )

        mse = np.mean(
            (y - self.activation(X @ self.weights)) ** 2
        )
        self.mse_history.append(mse)

        if mse <= mse_threshold:
            break
```

**Implementation detail:** the same `fit()` method is inherited by both classes. For Perceptron, `output` is the hard-threshold class prediction. For Adaline, it is the continuous linear output. The MSE history is recorded for both, but the Perceptron's weight update is not gradient descent on MSE.

### 5.2 `T1_train.py` — selecting classes and training

After preprocessing, the code selects the two requested species and converts them into binary labels:

```python
ia, ib = SPECIES.index(class_a), SPECIES.index(class_b)

train = train[train["Species"].isin([ia, ib])]
test = test[test["Species"].isin([ia, ib])]

x_train = train[features].to_numpy()
y_train = (
    train["Species"] == ib
).astype(int).to_numpy()

x_test = test[features].to_numpy()
y_test = (
    test["Species"] == ib
).astype(int).to_numpy()
```

The first selected class becomes label `0`; the second selected class becomes label `1`.

The requested model is then initialized and trained:

```python
Model = Perceptron if model_name == "Perceptron" else Adaline

model = Model(
    num_features=len(features),
    lr=lr,
    bias=use_bias,
    seed=int(seed)
)

model.fit(
    x_train,
    y_train,
    epochs=epochs,
    mse_threshold=mse_threshold
)
```

The training function calculates accuracy and creates the confusion matrix:

```python
train_acc = np.mean(
    model.predict(x_train) == y_train
)
test_acc = np.mean(
    model.predict(x_test) == y_test
)

pred = model.predict(x_test)

cm = pd.crosstab(
    pd.Series(y_test, name="Actual").map(
        {0: class_a, 1: class_b}
    ),
    pd.Series(pred, name="Predicted").map(
        {0: class_a, 1: class_b}
    )
)
```

The confusion matrix is built with pandas `crosstab`, not a scikit-learn metrics function.

### 5.3 `T1_GUI.py` — GUI summary

The Streamlit GUI allows the user to select:

- Two input features.
- Two penguin species.
- Perceptron or Adaline.
- Learning rate, epochs, and MSE threshold.
- Bias on/off and random seed.

After training, it displays train/test accuracy, final MSE, test error rate, the decision-line scatter plot, MSE per epoch, and the test confusion matrix.

The GUI calls `train_model()` from `T1_train.py`. It does not contain the neuron learning implementation itself.

## 6. Training workflow

The complete process is:

1. Load the dataset.
2. Encode the species and origin categories.
3. Split each species into 30 training and 20 test samples.
4. Fill missing feature values using training medians.
5. Standardize using training means and standard deviations.
6. Keep the two species selected by the user.
7. Convert their labels to 0 and 1.
8. Initialize Perceptron or Adaline weights.
9. Train sample by sample for the requested epochs.
10. Calculate MSE after each epoch.
11. Predict the test samples.
12. Calculate accuracy and the confusion matrix.
13. Plot the learned decision line and MSE history.

## 7. Evaluation

### Accuracy

$$
Accuracy=\frac{\text{Number of correct predictions}}
{\text{Total number of predictions}}
$$

The selected two classes contribute 40 test samples in total.

### Confusion matrix

Rows represent actual classes and columns represent predicted classes.

|                |      Predicted class 0 |      Predicted class 1 |
| -------------- | ---------------------: | ---------------------: |
| Actual class 0 |        Correct class 0 | Class 0 predicted as 1 |
| Actual class 1 | Class 1 predicted as 0 |        Correct class 1 |

The diagonal contains correct predictions. The other cells contain classification errors.

### Lab 3 report experiments

The lab asks for at least five feature/class combinations for **each** algorithm. The report should include good and poor performance examples, the decision-boundary plots, and a written explanation of how the selected features separate (or fail to separate) the two classes. It should finish by identifying which features achieved the highest accuracy in the experiments.

For each experiment, record the two features, two classes, algorithm, learning rate, epochs, bias setting, accuracy, and the plot.

## 8. Running the task

Run from the project directory that contains `T1_GUI.py` and the `data` folder:

```bash
pip install numpy pandas matplotlib streamlit
streamlit run T1_GUI.py
```

Select the experiment settings and press **Train**.

## 9. Important implementation notes

- Task 1 is binary classification: only two species are selected for one run.
- The model uses two input features, so its linear decision boundary is a line.
- The Perceptron uses threshold 0; Adaline uses threshold 0.5 for class prediction.
- The GUI's MSE threshold is passed to both models. For Perceptron, the recorded MSE is an evaluation value; its update is based on the hard class output.
- `OriginLocation` is converted to integer category codes. Those codes are category identifiers, not measurements of a natural numeric distance.
- The code uses a fixed split seed of 42 in `split()`. The GUI's random seed initializes the model weights; it does not change the train/test split seed.
- The decision-line equation divides by the second feature's weight. If that weight is zero, a finite line cannot be drawn using this equation.

## 10. Summary

Task 1 compares two single-neuron classifiers. Perceptron learns by correcting class predictions, while Adaline learns from continuous output error and uses MSE. The decision boundary, MSE plot, accuracy, and confusion matrix help explain how the algorithm and selected features affect classification.
