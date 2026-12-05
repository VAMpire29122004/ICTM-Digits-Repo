"""Inspect and benchmark every model in Models_on_app/ (sklearn .joblib and Keras .keras).

    python inspect_models.py

Prints what each model really is, whether it loads, its clean MNIST test accuracy,
its accuracy on randomly shifted digits (+/-4 px), and single-image latency.
Writes model_benchmark.csv. Use it first to see why the en model failed.
"""
import argparse, glob, os, traceback
import numpy as np, pandas as pd, sklearn
from og_utils import evaluate, load_mnist, shift_images

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="Models_on_app")
ap.add_argument("--synthetic", action="store_true")
args = ap.parse_args()

_, _, xte, yte = load_mnist(args.synthetic)
xshift = shift_images(xte)
print(f"sklearn {sklearn.__version__}")
rows = []


def sk_predict(model):
    def fn(x):
        p = model.predict(x.reshape(len(x), -1))
        if np.issubdtype(np.asarray(p).dtype, np.floating) and not np.allclose(p, np.rint(p)):
            fn.regressor = True            # continuous outputs => a regressor, not a classifier
            p = np.clip(np.rint(p), 0, 9)
        return np.asarray(p).astype(int)
    fn.regressor = False
    return fn


for path in sorted(glob.glob(os.path.join(args.dir, "*"))):
    name = os.path.basename(path)
    row = dict(file=name, size_mb=round(os.path.getsize(path) / 1e6, 1))
    print("\n==", name)
    try:
        if name.endswith(".joblib"):
            import joblib
            model = joblib.load(path)
            row["type"] = type(model).__name__
            params = model.get_params(deep=False)
            keep = {k: v for k, v in params.items()
                    if k in ("penalty", "l1_ratio", "alpha", "C", "solver", "n_estimators",
                             "loss", "steps", "max_iter")}
            print("type:", row["type"], keep)
            coef = getattr(model, "coef_", None)
            if coef is not None:
                print("coef_ shape:", np.shape(coef), "(2-D => one row per class; 1-D => regressor)")
            fn = sk_predict(model)
        else:
            import tensorflow as tf
            model = tf.keras.models.load_model(path)
            row["type"] = "Keras"
            shape = tuple(model.input_shape[1:])
            print("input shape:", shape, "| params:", model.count_params())
            row["params"] = model.count_params()
            fn = lambda x, m=model, s=shape: np.argmax(m.predict(x.reshape((-1,) + s), verbose=0), axis=1)
            fn.regressor = False
        clean, shifted, ms = evaluate(fn, xte, yte, xshift)
        row.update(mnist_test_acc=round(clean, 4), shifted_acc=round(shifted, 4),
                   latency_ms=round(ms, 1), regressor_like=fn.regressor)
        print(row)
    except Exception:
        row["error"] = traceback.format_exc().strip().splitlines()[-1]
        print("FAILED TO LOAD/RUN:\n", traceback.format_exc())
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("model_benchmark.csv", index=False)
print("\n", df.to_string(index=False))
