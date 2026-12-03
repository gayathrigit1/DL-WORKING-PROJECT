"""
Tree Nuts DL Project — Foundations: Perceptron (AND / OR) & MLP_XOR
-------------------------------------------------------------------
Reproduces the exact NumPy algorithms from:
  - `Perceptron_AND.py` (Step activation, lr=0.1, max epochs=20)
  - `Perceptron_OR.py`  (Step activation, lr=0.1, max epochs=20)
  - `MLP_XOR.py`        (2 -> 4 -> 1 Sigmoid network, lr=0.5, epochs=10000, seed=42)

Also includes a single-layer Perceptron on XOR to illustrate linear inseparability.
"""

from __future__ import annotations

from typing import Any

import numpy as np

X_GATE = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)

TARGETS = {
    "AND": np.array([0, 0, 0, 1], dtype=np.int64),
    "OR": np.array([0, 1, 1, 1], dtype=np.int64),
    "XOR": np.array([0, 1, 1, 0], dtype=np.int64),
}


def _step(value: float) -> int:
    return 1 if value >= 0 else 0


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def train_numpy_perceptron(
    gate_name: str,
    learning_rate: float = 0.1,
    epochs: int = 20,
) -> dict[str, Any]:
    """Run the exact Perceptron algorithm from Perceptron_AND.py / Perceptron_OR.py."""
    y = TARGETS[gate_name]
    weights = np.zeros(2, dtype=np.float64)
    bias = 0.0

    converged_epoch: int | None = None
    error_history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        errors = 0
        for inputs, target in zip(X_GATE, y):
            net = float(np.dot(inputs, weights) + bias)
            prediction = _step(net)
            error = int(target) - prediction
            weights += learning_rate * error * inputs
            bias += learning_rate * error
            if error != 0:
                errors += 1

        error_history.append({"epoch": epoch, "errors": errors})
        if errors == 0:
            converged_epoch = epoch
            break

    truth_table = []
    correct = 0
    for inputs, target in zip(X_GATE, y):
        net = float(np.dot(inputs, weights) + bias)
        prediction = _step(net)
        is_ok = prediction == int(target)
        if is_ok:
            correct += 1
        truth_table.append(
            {
                "x1": int(inputs[0]),
                "x2": int(inputs[1]),
                "target": int(target),
                "net": round(net, 4),
                "probability": 1.0 if prediction == 1 else 0.0,
                "prediction": prediction,
                "correct": is_ok,
            }
        )

    # 2D decision boundary grid over [-0.2, 1.2] x [-0.2, 1.2]
    grid_size = 21
    coords = np.linspace(-0.2, 1.2, grid_size)
    grid_probs = []
    for cx in coords:
        row = []
        for cy in coords:
            net = float(cx * weights[0] + cy * weights[1] + bias)
            row.append(1.0 if net >= 0 else 0.0)
        grid_probs.append(row)

    return {
        "name": f"Perceptron — {gate_name} Gate",
        "source_file": f"Perceptron_{gate_name}.py" if gate_name in ("AND", "OR") else "Perceptron (XOR Demo)",
        "activation": "Step (net >= 0 ? 1 : 0)",
        "learning_rate": learning_rate,
        "max_epochs": epochs,
        "epochs_run": len(error_history),
        "converged": converged_epoch is not None,
        "converged_epoch": converged_epoch,
        "accuracy": round((correct / 4) * 100.0, 1),
        "correct_count": correct,
        "final_loss": float(error_history[-1]["errors"]),
        "weights": {
            "w1": round(float(weights[0]), 4),
            "w2": round(float(weights[1]), 4),
            "bias": round(float(bias), 4),
        },
        "truth_table": truth_table,
        "loss_history": [
            {"epoch": item["epoch"], "loss": item["errors"]} for item in error_history
        ],
        "grid_coords": [round(float(c), 2) for c in coords.tolist()],
        "grid_probs": grid_probs,
    }


def train_numpy_mlp_xor(
    learning_rate: float = 0.5,
    epochs: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the exact 2->4->1 Sigmoid MLP algorithm from MLP_XOR.py."""
    np.random.seed(seed)
    y = TARGETS["XOR"].reshape(-1, 1).astype(np.float64)

    W1 = np.random.randn(2, 4)
    b1 = np.zeros((1, 4))
    W2 = np.random.randn(4, 1)
    b2 = np.zeros((1, 1))

    loss_history: list[dict[str, float]] = []
    sample_every = max(1, epochs // 25)
    loss = 0.0

    for epoch in range(1, epochs + 1):
        hidden = _sigmoid(np.dot(X_GATE, W1) + b1)
        output = _sigmoid(np.dot(hidden, W2) + b2)

        loss = float(
            -np.mean(y * np.log(output + 1e-8) + (1 - y) * np.log(1 - output + 1e-8))
        )

        output_error = output - y
        dW2 = np.dot(hidden.T, output_error) / len(X_GATE)
        db2 = np.mean(output_error, axis=0, keepdims=True)

        hidden_error = np.dot(output_error, W2.T) * hidden * (1 - hidden)
        dW1 = np.dot(X_GATE.T, hidden_error) / len(X_GATE)
        db1 = np.mean(hidden_error, axis=0, keepdims=True)

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        if epoch == 1 or epoch % sample_every == 0 or epoch == epochs:
            loss_history.append({"epoch": epoch, "loss": round(loss, 6)})

    hidden = _sigmoid(np.dot(X_GATE, W1) + b1)
    output = _sigmoid(np.dot(hidden, W2) + b2)
    predictions = (output >= 0.5).astype(int)

    truth_table = []
    correct = 0
    for idx, inputs in enumerate(X_GATE):
        target = int(y[idx, 0])
        pred = int(predictions[idx, 0])
        prob = float(output[idx, 0])
        is_ok = pred == target
        if is_ok:
            correct += 1
        truth_table.append(
            {
                "x1": int(inputs[0]),
                "x2": int(inputs[1]),
                "target": target,
                "probability": round(prob, 4),
                "prediction": pred,
                "correct": is_ok,
            }
        )

    # 2D decision boundary grid over [-0.2, 1.2] x [-0.2, 1.2]
    grid_size = 21
    coords = np.linspace(-0.2, 1.2, grid_size)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    grid_points = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)
    g_hidden = _sigmoid(np.dot(grid_points, W1) + b1)
    g_out = _sigmoid(np.dot(g_hidden, W2) + b2).reshape(grid_size, grid_size)

    return {
        "name": "MLP_XOR (2 -> 4 -> 1)",
        "source_file": "MLP_XOR.py",
        "activation": "Sigmoid",
        "learning_rate": learning_rate,
        "epochs_run": epochs,
        "parameter_count": int(W1.size + b1.size + W2.size + b2.size),
        "accuracy": round((correct / 4) * 100.0, 1),
        "correct_count": correct,
        "final_loss": round(loss, 6),
        "truth_table": truth_table,
        "loss_history": loss_history,
        "grid_coords": [round(float(c), 2) for c in coords.tolist()],
        "grid_probs": [[round(float(val), 3) for val in row] for row in g_out.tolist()],
    }


def run_logic_gates_suite(
    perceptron_epochs: int = 20,
    mlp_epochs: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Perceptron_AND, Perceptron_OR, Perceptron XOR demo, and MLP_XOR."""
    return {
        "seed": seed,
        "perceptron_and": train_numpy_perceptron("AND", learning_rate=0.1, epochs=perceptron_epochs),
        "perceptron_or": train_numpy_perceptron("OR", learning_rate=0.1, epochs=perceptron_epochs),
        "perceptron_xor": train_numpy_perceptron("XOR", learning_rate=0.1, epochs=perceptron_epochs),
        "mlp_xor": train_numpy_mlp_xor(learning_rate=0.5, epochs=mlp_epochs, seed=seed),
    }


if __name__ == "__main__":
    results = run_logic_gates_suite()
    for key in ("perceptron_and", "perceptron_or", "perceptron_xor", "mlp_xor"):
        item = results[key]
        print(
            f"{item['name']} ({item['source_file']}): "
            f"Accuracy={item['accuracy']}% ({item['correct_count']}/4), "
            f"Final Loss/Errors={item['final_loss']}"
        )
