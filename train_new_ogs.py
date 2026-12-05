"""Train the new OG (traditional ML) models for ICTM-Digits.

Run from the project root:
    python train_new_ogs.py                    # train kNN, SVM, HistGradientBoosting
    python train_new_ogs.py --only knn hgb     # train a subset (en is optional and never run by default)
    python train_new_ogs.py --fast             # 20k training images, quick dry run
Each model is saved as <name>_model_mnistdataset.joblib in Models_on_app/.
kNN and SVM are sklearn Pipelines (PCA -> classifier), so the app just calls
model.predict(x.reshape(1, 784)) exactly like the Random Forest.
"""
import argparse, os, shutil, time
import joblib, pandas as pd, sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from og_utils import evaluate, load_mnist, shift_images

BUILDERS = {
    # Elastic-net logistic regression (fast, version-stable, coef_ has one row per class)
    "en": lambda: SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=1e-4,
                                l1_ratio=0.5, max_iter=50, tol=1e-3, random_state=0),
    "knn": lambda: Pipeline([
        ("pca", PCA(n_components=50, random_state=0)),
        ("clf", KNeighborsClassifier(n_neighbors=3, weights="distance", n_jobs=-1)),
    ]),
    "svm": lambda: Pipeline([
        ("pca", PCA(n_components=50, random_state=0)),
        ("clf", SVC(kernel="rbf", C=5, gamma="scale")),
    ]),
    "hgb": lambda: HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, early_stopping=True,
        n_iter_no_change=10, random_state=0),
}

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", choices=list(BUILDERS), default=["knn", "svm", "hgb"])
ap.add_argument("--out", default="Models_on_app")
ap.add_argument("--archive", default="Models_archive", help="old files are moved here, never overwritten")
ap.add_argument("--fast", action="store_true", help="train on 20k images only")
ap.add_argument("--synthetic", action="store_true", help="fake data, for smoke tests")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
xtr, ytr, xte, yte = load_mnist(args.synthetic)
if args.fast:
    xtr, ytr = xtr[:20000], ytr[:20000]
xtr_flat = xtr.reshape(len(xtr), -1)
xshift = shift_images(xte)
print(f"sklearn {sklearn.__version__} | train {xtr_flat.shape} | test {xte.shape}")

rows = []
for name in args.only:
    model = BUILDERS[name]()
    t = time.time()
    model.fit(xtr_flat, ytr)
    fit_s = time.time() - t
    path = os.path.join(args.out, f"{name}_model_mnistdataset.joblib")
    if os.path.exists(path):  # keep the old file instead of overwriting it
        os.makedirs(args.archive, exist_ok=True)
        shutil.move(path, os.path.join(args.archive, f"{os.path.basename(path)}.{int(time.time())}.bak"))
    joblib.dump(model, path, compress=3)
    predict = lambda x, m=model: m.predict(x.reshape(len(x), -1))
    clean, shifted, ms = evaluate(predict, xte, yte, xshift)
    rows.append(dict(model=name, mnist_test_acc=round(clean, 4),
                     shifted_acc=round(shifted, 4), latency_ms=round(ms, 1),
                     file_mb=round(os.path.getsize(path) / 1e6, 1), fit_seconds=round(fit_s)))
    print(rows[-1])

df = pd.DataFrame(rows)
df.to_csv("new_og_benchmark.csv", index=False)
print("\n", df.to_string(index=False))
