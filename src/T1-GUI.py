import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from training import (
    FEATURES,
    SPECIES,
    load_data,
    train_model,
    train_mlp,
)

st.set_page_config(page_title="Penguins Neural Networks", layout="wide")
st.title("Penguins Neural Networks Lab")

df = st.cache_data(load_data)()

st.sidebar.header("Lab Selection")
task = st.sidebar.radio(
    "Select Task",
    ["Task 1: Perceptron/Adaline", "Task 2: MLP Backprop"],
)


# ==================================================================
# TASK 1
# ==================================================================
if task == "Task 1: Perceptron/Adaline":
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

    if st.sidebar.button("Train Task 1", type="primary"):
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
            xs = np.array(
                [all_x[:, 0].min() - 0.5, all_x[:, 0].max() + 0.5]
            )
            try:
                ax.plot(xs, result.model.line(xs), "k--",
                        label="Decision line")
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


# ==================================================================
# TASK 2
# ==================================================================
else:
    st.sidebar.header("Task 2 Settings")
    activation = st.sidebar.selectbox(
        "Activation Function", ["Sigmoid", "Tanh"]
    )

    num_hidden = st.sidebar.number_input(
        "Number of hidden layers", min_value=1, max_value=5, value=2
    )
    layers_str = st.sidebar.text_input(
        "Neurons per hidden layer (comma separated)", "16, 16"
    )

    try:
        hidden_nodes = [
            int(x.strip()) for x in layers_str.split(",") if x.strip()
        ]
    except ValueError:
        hidden_nodes = []

    lr = st.sidebar.number_input(
        "Learning rate",
        0.0001,
        1.0,
        0.01,
        step=0.001,
        format="%.4f",
    )
    epochs = st.sidebar.slider("Epochs", 1, 500, 300)
    use_bias = st.sidebar.checkbox("Use bias", value=True)
    seed = st.sidebar.number_input(
        "Random seed", 0, 9999, 42, key="mlp_seed"
    )

    nodes_ok = (
        len(hidden_nodes) == int(num_hidden)
        and all(n > 0 for n in hidden_nodes)
    )
    if not nodes_ok:
        st.sidebar.error(
            f"Please provide exactly {int(num_hidden)} positive "
            f"integer value(s) for neurons."
        )

    if st.sidebar.button("Train Task 2", type="primary"):
        if not nodes_ok:
            st.error("Fix the hidden-neuron input before training.")
        else:
            with st.spinner("Training Multi-Layer Perceptron..."):
                (
                    model,
                    train_acc,
                    test_acc,
                    cm,
                    means,
                    stds,
                    medians,
                ) = train_mlp(
                    df,
                    activation,
                    hidden_nodes,
                    lr,
                    epochs,
                    use_bias,
                    seed=int(seed),
                )

            st.session_state["mlp_model"] = model
            st.session_state["mlp_means"] = means
            st.session_state["mlp_stds"] = stds
            st.session_state["mlp_medians"] = medians
            st.session_state["mlp_result"] = (
                activation, int(num_hidden), model, train_acc, test_acc, cm
            )

    # Results live in session_state so they survive the rerun that
    # happens when "Predict species" is clicked.
    if "mlp_result" in st.session_state:
        act, n_layers, model, train_acc, test_acc, cm = (
            st.session_state["mlp_result"]
        )

        st.header(f"Results: {act} with {n_layers} hidden layers")
        c1, c2 = st.columns(2)
        c1.metric("Train Accuracy", f"{train_acc:.2%}")
        c2.metric("Test Accuracy", f"{test_acc:.2%}")

        left, right = st.columns(2)
        with left:
            st.subheader("Error per epoch")
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(
                range(1, len(model.mse_history) + 1),
                model.mse_history,
            )
            ax.set_xlabel("Epoch")
            ax.set_ylabel("MSE")
            ax.grid(alpha=0.3)
            st.pyplot(fig)

        with right:
            st.subheader("Confusion Matrix (Test)")
            st.dataframe(pd.DataFrame(cm, index=SPECIES, columns=SPECIES))

    if "mlp_model" in st.session_state:
        st.divider()
        st.subheader("Classify a single penguin")

        defaults = st.session_state["mlp_medians"]
        cols = st.columns(len(FEATURES))
        sample = []
        for i, f in enumerate(FEATURES):
            with cols[i]:
                sample.append(
                    st.number_input(
                        f,
                        value=float(defaults[f]),
                        format="%.3f",
                        key=f"mlp_sample_{f}",
                    )
                )

        if st.button("Predict species"):
            x = np.array(sample, dtype=float)
            x_scaled = (
                x - st.session_state["mlp_means"].to_numpy()
            ) / st.session_state["mlp_stds"].to_numpy()

            out = st.session_state["mlp_model"].forward(x_scaled)
            pred = int(np.argmax(out))

            st.success(f"Predicted species: **{SPECIES[pred]}**")
            st.caption(
                "Raw output activations: "
                + ", ".join(
                    f"{SPECIES[i]}={v:.3f}"
                    for i, v in enumerate(out)
                )
            )