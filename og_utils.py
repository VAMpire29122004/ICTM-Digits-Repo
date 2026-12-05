"""Shared helpers for the ICTM-Digits OG-model tools."""
import time
import numpy as np


def load_mnist(synthetic=False):
    """Return x_train, y_train, x_test, y_test. x is float32 (N, 28, 28) in [0, 1]."""
    if synthetic:  # tiny fake dataset, only for smoke-testing the scripts
        rng = np.random.default_rng(0)

        def fake(n):
            y = rng.integers(0, 10, n)
            x = rng.random((n, 28, 28), dtype=np.float32) * 0.1
            for i, d in enumerate(y):
                r, c = 3 + 2 * (d % 5), 3 + 2 * (d // 2)
                x[i, r:r + 10, c:c + 6] += 0.9
            return np.clip(x, 0, 1), y

        xtr, ytr = fake(3000)
        xte, yte = fake(1000)
        return xtr, ytr, xte, yte

    try:
        from tensorflow.keras.datasets import mnist
        (xtr, ytr), (xte, yte) = mnist.load_data()
    except Exception:
        from sklearn.datasets import fetch_openml
        X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
        y = y.astype(int)
        xtr, ytr = X[:60000].reshape(-1, 28, 28), y[:60000]
        xte, yte = X[60000:].reshape(-1, 28, 28), y[60000:]
    return xtr.astype("float32") / 255.0, ytr, xte.astype("float32") / 255.0, yte


def shift_images(x, max_shift=4, seed=0):
    """Randomly shift every image by up to +/-max_shift px (simulates off-center drawings)."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    for i in range(len(x)):
        dy, dx = rng.integers(-max_shift, max_shift + 1, 2)
        out[i] = np.roll(x[i], (int(dy), int(dx)), axis=(0, 1))
    return out


def evaluate(predict_fn, x_test, y_test, x_shift):
    """predict_fn takes (N, 28, 28) and returns integer labels.
    Returns (clean_acc, shifted_acc, median single-image latency in ms)."""
    clean = float((predict_fn(x_test) == y_test).mean())
    shifted = float((predict_fn(x_shift) == y_test).mean())
    one, times = x_test[:1], []
    for _ in range(30):
        t = time.perf_counter()
        predict_fn(one)
        times.append(time.perf_counter() - t)
    return clean, shifted, 1000 * float(np.median(times))
