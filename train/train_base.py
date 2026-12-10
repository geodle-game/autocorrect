"""Train the frozen base scorer. Mirrors core.js Scorer.forward exactly.
Writes weights.json for the web harness."""
import json, numpy as np

FEATURE_DIM, PROJ_DIM, HIDDEN_DIM = 1043, 8, 16

def forward(params, X):
    W1, b1, W2, b2, w3, b3 = params
    p = np.tanh(X @ W1 + b1)          # (N, PROJ)
    h = np.tanh(p @ W2 + b2)          # (N, HID)
    z = h @ w3 + b3                   # (N,)
    return 1 / (1 + np.exp(-z))

def main():
    d = np.load("train/data.npz")
    X, y = d["X"], d["y"]
    rng = np.random.default_rng(0)
    params = [rng.normal(0, 0.05, (FEATURE_DIM, PROJ_DIM)),
              np.zeros(PROJ_DIM),
              rng.normal(0, 0.05, (PROJ_DIM, HIDDEN_DIM)),
              np.zeros(HIDDEN_DIM),
              rng.normal(0, 0.05, HIDDEN_DIM),
              0.0]
    lr, epochs = 0.05, 30
    for ep in range(epochs):
        # forward + manual backprop (small net; keep it explicit)
        W1, b1, W2, b2, w3, b3 = params
        p = np.tanh(X @ W1 + b1)
        h = np.tanh(p @ W2 + b2)
        z = h @ w3 + b3
        prob = 1 / (1 + np.exp(-z))
        err = prob - y
        dz = err / len(y)
        dw3 = h.T @ dz; db3 = dz.sum()
        dh = np.outer(dz, w3) * (1 - h**2)
        dW2 = p.T @ dh; db2 = dh.sum(0)
        dp = (dh @ W2.T) * (1 - p**2)
        dW1 = X.T @ dp; db1 = dp.sum(0)
        params = [W1 - lr*dW1, b1 - lr*db1, W2 - lr*dW2, b2 - lr*db2,
                  w3 - lr*dw3, b3 - lr*db3]
        loss = float(-(y*np.log(prob+1e-9) + (1-y)*np.log(1-prob+1e-9)).mean())
        acc = float(((prob > 0.5) == y).mean())
        print(f"epoch {ep+1:02d} loss={loss:.4f} acc={acc:.3f}")

    W1, b1, W2, b2, w3, b3 = params
    out = {
        "version": 1,
        "dims": {"FEATURE_DIM": FEATURE_DIM, "PROJ_DIM": PROJ_DIM, "HIDDEN_DIM": HIDDEN_DIM},
        "W1": W1.flatten().tolist(), "b1": b1.tolist(),
        "W2": W2.flatten().tolist(), "b2": b2.tolist(),
        "w3": w3.tolist(), "b3": float(b3),
    }
    with open("weights.json", "w") as f:
        json.dump(out, f)
    print("wrote weights.json")

if __name__ == "__main__":
    main()
