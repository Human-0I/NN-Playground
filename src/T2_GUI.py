import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from T2_train import (
    FEATURES,
    SPECIES,
    load_data,
    train_mlp,
)

st.set_page_config(page_title="Penguins Task 2", layout="wide")
st.title("Task 2: MLP Backpropagation")

df = st.cache_data(load_data)()

st.sidebar.header("Task 2 Settings")

activation = st.sidebar.selectbox(
    "Activation Function",
    ["Sigmoid", "Tanh"],
)

layers_str = st.sidebar.text_input(
    "Neurons/hidden layer(comma separated)",
    "8, 8",
)

try:
    hidden_nodes = [
        int(x.strip()) for x in layers_str.split(",") if x.strip()
    ]
except ValueError:
    hidden_nodes = []

nodes_ok = bool(hidden_nodes) and all(n > 0 for n in hidden_nodes)

if nodes_ok:
    st.sidebar.caption(
        f"Detected {len(hidden_nodes)}"
    )
else:
    st.sidebar.error(
        "provide positive integer "
        "for neurons"
    )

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
    "Random seed", 0, None, 42, key="mlp_seed"
)

if st.sidebar.button("Train", type="primary"):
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
            activation,
            hidden_nodes,
            model,
            train_acc,
            test_acc,
            cm,
        )


if "mlp_result" in st.session_state:
    act, hidden_nodes_saved, model, train_acc, test_acc, cm = (
        st.session_state["mlp_result"]
    )

    st.header(
        f"Results: {act} with {len(hidden_nodes_saved)} hidden layers"
    )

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
        st.dataframe(
            pd.DataFrame(cm, index=SPECIES, columns=SPECIES)
        )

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