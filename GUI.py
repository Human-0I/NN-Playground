import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from SNN import Perceptron, Adaline

st.set_page_config(page_title="Penguins: Perceptron vs Adaline", layout="wide")
st.title("Penguins: Perceptron vs Adaline")

FEATURES = ["CulmenLength", "CulmenDepth", "FlipperLength", "OriginLocation", "BodyMass"]
SPECIES = ["Adelie", "Chinstrap", "Gentoo"]


@st.cache_data
def load_data():
    df = pd.read_csv("data/penguins.csv")
    df["Species"] = pd.factorize(df["Species"])[0]
    # OriginLocation is text, so turn it into numbers (missing stays missing)
    codes = pd.factorize(df["OriginLocation"])[0]
    df["OriginLocation"] = pd.Series(codes, index=df.index).where(codes != -1)
    return df


def split(df, n_train=30, seed=42):
    """Take 30 samples per species for train, the rest for test."""
    train_parts, test_parts = [], []
    for s in sorted(df["Species"].unique()):
        sub = df[df["Species"] == s].sample(frac=1, random_state=seed)
        train_parts.append(sub.iloc[:n_train])
        test_parts.append(sub.iloc[n_train:])
    return pd.concat(train_parts).copy(), pd.concat(test_parts).copy()


df = load_data()

# ---------------- Sidebar ----------------
st.sidebar.header("Settings")

f1 = st.sidebar.selectbox("Feature 1 (x axis)", FEATURES, index=0)
f2 = st.sidebar.selectbox("Feature 2 (y axis)", [f for f in FEATURES if f != f1], index=0)
feat = [f1, f2]

model_name = st.sidebar.radio("Model", ["Perceptron", "Adaline"])

st.sidebar.markdown("**Classes**")
class_a = st.sidebar.selectbox("Class 0", SPECIES, index=0)
class_b = st.sidebar.selectbox("Class 1", [s for s in SPECIES if s != class_a], index=0)

lr = st.sidebar.number_input("Learning rate", 0.0001, 1.0, 0.01, step=0.001, format="%.4f")
epochs = st.sidebar.slider("Epochs", 1, 500, 50)
use_bias = st.sidebar.checkbox("Use bias", value=True)
seed = st.sidebar.number_input("Random seed", 0, 9999, 42)

run = st.sidebar.button("Train", type="primary")

# ---------------- Training ----------------
if run:
    train, test = split(df)

    # fill missing values with the TRAIN median
    medians = train[FEATURES].median()
    train[FEATURES] = train[FEATURES].fillna(medians)
    test[FEATURES] = test[FEATURES].fillna(medians)

    # scale with TRAIN mean and std
    means = train[FEATURES].mean()
    stds = train[FEATURES].std()
    train[FEATURES] = (train[FEATURES] - means) / stds
    test[FEATURES] = (test[FEATURES] - means) / stds

    # keep only the 2 chosen classes, relabel to 0 and 1
    ia, ib = SPECIES.index(class_a), SPECIES.index(class_b)
    train = train[train["Species"].isin([ia, ib])]
    test = test[test["Species"].isin([ia, ib])]

    x_train = train[feat].to_numpy()
    y_train = (train["Species"] == ib).astype(int).to_numpy()
    x_test = test[feat].to_numpy()
    y_test = (test["Species"] == ib).astype(int).to_numpy()

    Model = Perceptron if model_name == "Perceptron" else Adaline
    model = Model(num_features=2, lr=lr, bias=use_bias, seed=int(seed))
    model.fit(x_train, y_train, epochs=epochs)

    train_acc = np.mean(model.predict(x_train) == y_train)
    test_acc = np.mean(model.predict(x_test) == y_test)
    final_mse = model.mse_history[-1]

    # ---------------- Results ----------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train accuracy", f"{train_acc:.2%}")
    c2.metric("Test accuracy", f"{test_acc:.2%}")
    c3.metric("Final MSE", f"{final_mse:.4f}")
    c4.metric("Test error rate", f"{1 - test_acc:.2%}")

    left, right = st.columns(2)

    # Decision line plot
    with left:
        st.subheader("Decision line")
        fig, ax = plt.subplots(figsize=(6, 5))
        for label, name, color in [(0, class_a, "tab:blue"), (1, class_b, "tab:orange")]:
            m = y_train == label
            ax.scatter(x_train[m, 0], x_train[m, 1], c=color, label=f"{name} (train)", alpha=0.8)
            m = y_test == label
            ax.scatter(x_test[m, 0], x_test[m, 1], c=color, marker="x", label=f"{name} (test)", alpha=0.6)

        all_x = np.vstack([x_train, x_test])
        xs = np.array([all_x[:, 0].min() - 0.5, all_x[:, 0].max() + 0.5])
        try:
            ys = model.line(xs)
            ax.plot(xs, ys, "k--", label="Decision line")
        except ZeroDivisionError:
            pass
        ax.set_ylim(all_x[:, 1].min() - 0.5, all_x[:, 1].max() + 0.5)
        ax.set_xlabel(f"{f1} (scaled)")
        ax.set_ylabel(f"{f2} (scaled)")
        ax.legend(fontsize=8)
        st.pyplot(fig)

    # Error per epoch plot
    with right:
        st.subheader("Error per epoch")
        fig2, ax2 = plt.subplots(figsize=(6, 5))
        ax2.plot(range(1, len(model.mse_history) + 1), model.mse_history)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MSE")
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

    # Confusion matrix
    st.subheader("Confusion matrix (test)")
    pred = model.predict(x_test)
    cm = pd.crosstab(
        pd.Series(y_test, name="Actual").map({0: class_a, 1: class_b}),
        pd.Series(pred, name="Predicted").map({0: class_a, 1: class_b}),
    )
    st.dataframe(cm)
else:
    st.info("Pick your settings on the left, then press **Train**.")