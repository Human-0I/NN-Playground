import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from T1_train import (
    FEATURES,
    SPECIES,
    load_data,
    train_model,
)

st.set_page_config(page_title="Penguins Task 1", layout="wide")
st.title("Task 1: Perceptron / Adaline")

df = st.cache_data(load_data)()

st.sidebar.header("Settings")

f1 = st.sidebar.selectbox("Feature 1 (x axis)", FEATURES, index=0)
f2 = st.sidebar.selectbox(
    "Feature 2 (y axis)",
    [f for f in FEATURES if f != f1],
    index=0,
)
feat = [f1, f2]

model_name = st.sidebar.radio("Model", ["Perceptron", "Adaline"])

st.sidebar.markdown("**Classes**")
class_a = st.sidebar.selectbox("Class 0", SPECIES, index=0)
class_b = st.sidebar.selectbox(
    "Class 1",
    [s for s in SPECIES if s != class_a],
    index=0,
)

mse_threshold = st.sidebar.number_input(
    "MSE threshold",
    min_value=0.0,
    value=0.0,
    step=0.001,
    format="%.4f",
)
lr = st.sidebar.number_input(
    "Learning rate",
    0.0001,
    1.0,
    0.01,
    step=0.001,
    format="%.4f",
)
epochs = st.sidebar.slider("Epochs", 1, 500, 50)
use_bias = st.sidebar.checkbox("Use bias", value=True)
seed = st.sidebar.number_input("Random seed", 0, 9999, 42)

if st.sidebar.button("Train", type="primary"):
    result = train_model(
        df,
        feat,
        class_a,
        class_b,
        model_name,
        lr=lr,
        epochs=epochs,
        use_bias=use_bias,
        seed=int(seed),
        mse_threshold=mse_threshold,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train accuracy", f"{result.train_accuracy:.2%}")
    c2.metric("Test accuracy", f"{result.test_accuracy:.2%}")
    c3.metric("Final MSE", f"{result.final_mse:.4f}")
    c4.metric("Test error rate", f"{1 - result.test_accuracy:.2%}")

    left, right = st.columns(2)

    with left:
        st.subheader("Decision line")
        fig, ax = plt.subplots(figsize=(6, 5))

        x_train, y_train = result.x_train, result.y_train
        x_test, y_test = result.x_test, result.y_test

        for label, name, color in [
            (0, class_a, "tab:blue"),
            (1, class_b, "tab:orange"),
        ]:
            m = y_train == label
            ax.scatter(
                x_train[m, 0],
                x_train[m, 1],
                c=color,
                label=f"{name} (train)",
                alpha=0.8,
            )

            m = y_test == label
            ax.scatter(
                x_test[m, 0],
                x_test[m, 1],
                c=color,
                marker="x",
                label=f"{name} (test)",
                alpha=0.6,
            )

        all_x = np.vstack([x_train, x_test])
        xs = np.array([all_x[:, 0].min() - 0.5, all_x[:, 0].max() + 0.5])

        try:
            ax.plot(xs, result.model.line(xs), "k--", label="Decision line")
        except ZeroDivisionError:
            pass

        ax.set_xlabel(f"{f1} (scaled)")
        ax.set_ylabel(f"{f2} (scaled)")
        ax.legend(fontsize=8)
        st.pyplot(fig)

    with right:
        st.subheader("Error per epoch")
        fig2, ax2 = plt.subplots(figsize=(6, 5))
        ax2.plot(
            range(1, len(result.model.mse_history) + 1),
            result.model.mse_history,
        )
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MSE")
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

    st.subheader("Confusion matrix (test)")
    st.dataframe(result.confusion_matrix)
